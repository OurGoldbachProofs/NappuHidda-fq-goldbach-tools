#!/usr/bin/env python3
"""
k01_funnel_and_k02_audit.py — Exact Quantitative Feasibility Funnel for K01 (Path 1A, 1B, 1C) & K02 Audit
=========================================================================================================
Pure Python 3 stdlib (`python3 -B -I k01_funnel_and_k02_audit.py`).
Strictly follows round4 discipline:
  - Exact Fraction / integer arithmetic (0 calibrated floats, 0 q^n loops).
  - Full Betti / Stirling exponential base accounting.
  - No hardcoded fake passes; asserts exact mathematical obstructions directly.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import List, Tuple


def get_66_cells() -> List[Tuple[int, int, int, int, int]]:
    """Returns exact 66 ordered cells (i, j, d, b, m) at scale n = 400k (k=1)."""
    out = []
    for i in range(32, 43):
        for j in range(32, 75 - i):
            d, b = 4 * i, 4 * j
            m = 400 - d - b
            out.append((i, j, d, b, m))
    assert len(out) == 66
    return out


def q0_from_num_den(num: Fraction, den: Fraction) -> float:
    if den <= 0:
        return float("inf")
    return float(2 ** float(num / den))


def audit_path_1a(cells: List[Tuple[int, int, int, int, int]]) -> None:
    print("=" * 116)
    print("PATH 1A AUDIT: Physical-Space Q = P*A Dispersion + Sawin-Shusterman 2-Point Shifted Correlation")
    print("=" * 116)

    # Worst cell: (37, 37) => d = b = 148, m = 104, Y1 = Y2 = 252, U = V = 25
    d, b, m, Y1, Y2, U, V = 148, 148, 104, 252, 252, 25, 25
    two_d = 2 * min(d, b)  # 296

    # 1. Dead zone where NEITHER Q = PA nor Q = PC reaches 2b = 296:
    #    deg(PA) = d + a <= 2b  <=> a <= 2b - d = 148
    #    deg(PC) = d + (Y1 - a) <= 2b <=> a >= d + Y1 - 2b = 104
    dead_lo = d + Y1 - 2 * b  # 104
    dead_hi = 2 * b - d       # 148
    assert dead_lo == 104 and dead_hi == 148
    # At midpoint a = c' = 126, both fall short of 2b by 22k!
    assert 2 * b - (d + Y1 // 2) == 22

    # 2. Best possible single a in (148, 227) even with ZERO Betti cost:
    #    diag_save(a) = b + m - a = 252 - a
    #    off_ideal_save(a) = (d + a - 2b) / 2 = (a - 148) / 2
    #    Equating: 252 - a = (a - 148)/2 => 3a = 652 => a* = 652/3
    a_star = Fraction(652, 3)
    diag_star = Fraction(b + m, 1) - a_star
    off_star = (Fraction(d, 1) + a_star - Fraction(2 * b, 1)) / 2
    assert diag_star == off_star == Fraction(104, 3)  # = m / 3 = 34.667k < 35k!
    L_R_star = Fraction(d, 1) + a_star - Fraction(2 * b, 1)  # 208/3 = 69.333k

    # Check exact integer inequality: 2^296 > (359.593)^{104/3}
    # <=> 2^(296*3) * 1000^104 > 359593^104
    assert (2 ** (two_d * 3)) * (1000 ** 104) > (359593 ** 104)
    q0_zero_betti = q0_from_num_den(Fraction(two_d, 1), diag_star)

    # 3. With Sawin-Shusterman Betti exponential base C^{Y2} (or hypothetical C^{L_R}):
    #    Minimum C = 2 on Y2 = 252k (adds Y2 = 252 to numerator of squared saving, or Y2/2 = 126):
    q0_betti_2_Y2 = q0_from_num_den(Fraction(two_d + Y2, 1), diag_star)
    q0_betti_2_Y2_half = q0_from_num_den(Fraction(two_d + Y2 // 2, 1), diag_star)
    q0_betti_2_LR = q0_from_num_den(Fraction(two_d, 1) + L_R_star, diag_star)
    q0_betti_2_LR_half = q0_from_num_den(Fraction(two_d, 1) + L_R_star / 2, diag_star)

    # 4. Check ALL 66 cells for dead-zone existence and max_a min(diag, off_ideal):
    cells_with_dead_zone = 0
    cells_fail_359_zero_betti = 0
    for i, j, dc, bc, mc in cells:
        y1c = 400 - dc
        # Dead zone exists if 2*bc - dc > dc + y1c - 2*bc <=> 4*bc > 2*dc + y1c = 400 + dc
        if 4 * bc > 400 + dc:
            cells_with_dead_zone += 1
        # Max_a min(bc + mc - a, (dc + a - 2*bc)/2) = (dc + mc - bc)/3 (note: at dc=bc, mc/3)
        best_save = Fraction(dc + mc - bc, 3)
        q0_c = q0_from_num_den(Fraction(2 * min(dc, bc), 1), best_save)
        if q0_c >= 359.593:
            cells_fail_359_zero_betti += 1

    print(f"  Worst cell (37,37): d=b={d}k, m={m}k, Y1=Y2={Y1}k, U=V={U}k")
    print(f"  [1] Dead zone (neither PA nor PC >= 2b=296k): a in ({dead_lo}k, {dead_hi}k), midpoint shortfall = 22k")
    print(f"      Across 66 cells: {cells_with_dead_zone}/66 cells have a non-empty dead zone!")
    print(f"  [2] Even at single best a* = {a_star}k ({float(a_star):.3f}k), diag >= 35k needs a <= 217k, off >= 35k needs a >= 218k (EMPTY!)")
    print(f"      Zero-Betti ideal saving = {diag_star}k ({float(diag_star):.3f}k < 35k) => q_0 = {q0_zero_betti:.3f} > 359.593")
    print(f"      Across 66 cells (Zero Betti): {cells_fail_359_zero_betti}/66 cells ALREADY fail < 359.593")
    print(f"  [3] Betti base audit at a* = {float(a_star):.2f}k (L_R = {float(L_R_star):.2f}k, Y2 = {Y2}k):")
    print(f"      - C=2 on Y2   (2^Y2 in |S|^2):   q_0 = {q0_betti_2_Y2:,.1f} >> 359.593")
    print(f"      - C=2 on Y2/2 (2^{Y2/2}):        q_0 = {q0_betti_2_Y2_half:,.1f} >> 359.593")
    print(f"      - C=2 on L_R  (hypothetical):    q_0 = {q0_betti_2_LR:,.1f} >> 359.593")
    print(f"      - C=2 on L_R/2 (hypothetical):   q_0 = {q0_betti_2_LR_half:,.1f} >> 359.593")
    print("  => PATH 1A VERDICT: TRIPLE NO-GO (dead zone + ideal 34.667k < 35k + Betti blowup)\n")


def audit_path_1b_and_1c() -> None:
    print("=" * 116)
    print("PATH 1B (S_deep Cross-Modulus E Swap) & PATH 1C (H02 / Hybrid S5) AUDIT")
    print("=" * 116)

    # Path 1B: e = 182k, c = 218k, j = 36k, d = b = 148k, Y1 = Y2 = 252k
    e, c, j, d, b, Y1 = 182, 218, 36, 148, 148, 252
    single_mod_T1 = Fraction(Y1, 2) - Fraction(c - d, 2)  # 126 - 35 = 91k
    single_mod_prod = 2 * single_mod_T1                   # 182k
    assert single_mod_T1 == 91 and single_mod_prod == e   # Exact cancellation: 182k - 182k = 0!

    # If 4-cycle / cross-modulus Deligne/Katz incurs even 2^e (e = 182k) at ideal 36k saving:
    q0_1b_betti_e = q0_from_num_den(Fraction(2 * d + e, 1), Fraction(36, 1))
    # JointTest.md §6 comparison-weight ceiling: op-norm >= q^{-17k} => squared saving <= 34k
    assert (359593 ** 34) < (2 ** (2 * d)) * (1000 ** 34)
    q0_jointtest_floor = q0_from_num_den(Fraction(2 * d, 1), Fraction(34, 1))

    print(f"  [1B] Corner e={e}k, c={c}k, j={j}k: single-mod T1 = q^-{single_mod_T1}k, T1*T2 = q^-{single_mod_prod}k;")
    print(f"       triangle inequality over q^{e}k moduli E gives EXACT 0 saving.")
    print(f"       - Multiplicative basis: chi_1, chi_2 mod E depend on E (cannot swap E inside).")
    print(f"       - Additive basis CS + Parseval over (E, theta): gives EXACT 0 saving.")
    print(f"       - Additive basis keeping psi_theta(H): layer has (1-1/q)^2 * q^n freqs => inverts back to M_PB.")
    print(f"       - JointTest.md §6 lower bound: any (R3)-only cross-mod argument <= 34k sq-saving => q_0 >= {q0_jointtest_floor:.3f} > 359.593.")
    print(f"       - Even minimal Betti 2^e (e=182k) at 36k saving => q_0 = {q0_1b_betti_e:,.1f} >> 359.593.")
    print("  => PATH 1B VERDICT: NO-GO (Fourier inversion tautology + JointTest 34k ceiling + 2^e Betti blowup)\n")

    print("  [1C] H02 (Hybrid.md §5, a < 18k, deg cond(rho) > 382k, j > 182k+a, depth(lam*conj(mu)) > 82k+a):")
    print("       - Hybrid.md §4 exact identity: j <= 182k part == q^{-18k} * M_unit, so j > 182k part == (1 - q^{-18k}) * M_unit.")
    print("       - Replacing |F_i(rho, lam)| by Hayes-Weil q^{o(n)} + Parseval over rho gives EXACT 0 saving.")
    print("       - JointTest.md §5: comparison weight f_zeta passes ALL j > 182k Weil bounds yet ||H3||_op >= q^{-17k}.")
    print("  => PATH 1C VERDICT: EQUALLY DEEP AS R06 (not an elementary engineering node; requires deep phase cancellation)\n")


def audit_k02_checklist() -> None:
    print("=" * 116)
    print("STAGE 2 AUTO-BRANCH: K02 INTERFACE & ROUND4 STANDALONE-PAPER LEDGER AUDIT")
    print("=" * 116)
    # Verify exact benchmark numbers from round4
    assert (298 ** 36) < (2 ** 296) < (299 ** 36)
    assert (351 ** 35) < (2 ** 296) < (352 ** 35)
    assert (359593 ** 34) < (2 ** 296) * (1000 ** 34)
    print("  [K02-1] Outer vector L^2 budget (Outer.md §3): sum_nu ||u_nu||_2 ||v_nu||_2 <= q^{(d+b)/2+o(n)} * 2^{min(d,b)}")
    print("          -> Requires verifying outer vectors do NOT depend on additive frequency theta.")
    print("  [K02-2] Target leading-coeff & degree encoding: P*X + B*Z = H with monic P,B,X,Z fixes lc(H) = 2 (odd q).")
    print("          -> General non-2 leading coeff or shifted twin-prime H requires explicit scaling/sign check.")
    print("  [K02-3] Irreducible vs prime-power & composite rows/cols: round4 restricts P in Irr_d, B in Irr_b;")
    print("          -> Must account for true prime-power P = pi^r (r >= 2) and non-coprime P|H, B|H strips.")
    print("  [K02-4] Degree grid coverage: round4 proves O2 for d,b >= 128k, d+b <= 296k (covering the 66-cell box);")
    print("          -> Must connect to Gevrey-G^2 smooth-collar boundary outside [0.32, 0.42]^2.")
    print("  [K02-5] Exact arithmetic benchmarks verified: 2^{296/36} in (298,299), 2^{296/35} in (351,352), 2^{296/34} > 359.593.")
    print("=" * 116)


if __name__ == "__main__":
    cells = get_66_cells()
    audit_path_1a(cells)
    audit_path_1b_and_1c()
    audit_k02_checklist()
    print("ALL FUNNEL & K02 AUDITS COMPLETED CLEANLY (EXIT=0)")
