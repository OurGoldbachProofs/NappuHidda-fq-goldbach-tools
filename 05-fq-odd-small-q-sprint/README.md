# Small Odd-Characteristic $\mathbb{F}_q[T]$ Sprint: Waves S19–S20 (`q = 5, 7`)

**Author:** `nap` (`@CappuChira`)  
Pure-stdlib Python 3 verification (`python -B -I`) · UTF-8 no-BOM + LF · Zero-PII

This directory records verified structural theorems, positive breakthroughs, and cleanly retired obstructions from Waves S19–S20 targeting full asymptotic `1 + o(1)` for affine twin primes and binary Goldbach over fixed small odd finite fields $\mathbb{F}_5[T]$ and $\mathbb{F}_7[T]$.

## Contents

- **[Wave S19 — $\mathrm{GL}_n(\mathbb{F}_q)$ Coxeter–Bruhat Iwahori–Hecke Audit & Circularity Theorem](wave_s19_gln_coxeter_hecke/S19_GLn_COXETER_HECKE_REPORT.md)**
  - Proves the `2n - 3` Exact Spectral Collapse Theorem, `ROW1-1x1`/`COL1-1x1` closed forms, exact three-zone spectrum ($O(q^{-n/2})$ Zone-2 $S_1$-norm decay), and 3-block parabolic vanishing of $\chi_{\mathrm{hook}}$.
  - Cleanly retires the route as a Chowla/twin-prime engine via the Codimension $n - 2$ No-Go Theorem and the **Exact Near-Steinberg Circularity Theorem** on $(2,1^{n-2})/(1^{n-2})$, alongside auxiliary kill-gates (Carlitz torsion, $\mathbb{F}_{q^2}/\mathbb{F}_q$ Galois norm descent, Artin–Schreier $F(T^p-T)$, base-field ascent $\mathbb{F}_5 \hookrightarrow \mathbb{F}_{5^k}$, and char-5 $\mathcal{B}_s(U,V)$ row/col shift overdetermination).

- **[Wave S20 — Smooth-Derivative $q$-VdC Theorem & Structural Obstruction Atlas](wave_s20_alien_mechanisms/S20_ALIEN_MECHANISMS_REPORT.md)** · **[Verify (`5/5 suites, 0 violations`)](wave_s20_alien_mechanisms/scripts/verify_s20_alien_mechanisms.py)** · **[Results JSON](wave_s20_alien_mechanisms/results/s20_results.json)**
  - **Positive Theorem (`Theorem 1`, `[T][N]`):** Iterated $q$-van der Corput ($A$-process) on Frobenius fibers $F = I(H) + G^p$ yields an unconditional, elementary, Lean-4.36-ready power-saving $k$-point Chowla bound $O_{p,k,\varepsilon}(p^{(1/p-\delta_{p,k,\varepsilon})n+o(n)})$ on the positive-density smooth-derivative sector $\mathcal{S}_{p,\varepsilon}(n)$ and all low-radical-derivative slices $\deg(\operatorname{odd}(F')) < (\frac{2}{p}-\varepsilon)n$ for every fixed odd prime $p \ge 3$ and $k \ge 1$ (including $q = 5, 7$).
  - **Retired Specific Routes (`T2`–`T6`, `[T][N]`):** Quadratic-pullback counterexample on $n/2$-dim linear slice $\{F((T-a)^2)\}$ (nonzero negative bias), exact $(G_0, G_1)$ bilinear separation (Marchenko–Pastur bulk, unique linear max, $+0.30n$ gap), dual equivalence of Halfway ODE and fixed-$Q$ $\mathrm{Frob}_5^{-1}$ shifted Burgess (single-modulus Weil RH fails for $q \le 149$), $S_{\mathrm{core}}$ Bézout-$Q$ Buchstab floor & $\mathrm{SL}_2(\mathbb{F}_5[T^5])$ Wronskian rigidity ($\le 0.015n$), `2612.02251v1` `Lemma proj` $p$-dim dual-space obstruction & `COMP_2poly` correlation, and Newton-Trace Hankel $K_U(V,W)$ kill-test (`5^{5n/6}` inflation).
  - **Honest Boundary Note:** Retiring `T2`–`T6` does **not** prove $q = 5, 7$ full `1 + o(1)` is unreachable; genuinely untested fronts (such as $Q$-averaged prime-modulus sums over $\mathcal{I}_{n-1}$ and non-static critical-polynomial mechanisms beyond `2612.01695v1`) remain open.

## Reproduction

```sh
python -B -I 05-fq-odd-small-q-sprint/wave_s20_alien_mechanisms/scripts/verify_s20_alien_mechanisms.py
```

Expected output: `S20_VERIFY_DONE ... total_violations=0` across all 5 suites (`iterated_qvdc_frobenius_fibers`, `quadratic_pullback_nogo`, `bilinear_separation_and_rank_max`, `ode_nullity_and_hankel_killtest`, `lemma_proj_dual_and_compensated_weight`).

## License

MIT License — Copyright (c) 2026 `nap` (`@CappuChira`).
