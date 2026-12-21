> B站关注NappuHidda谢谢喵

# NappuHidda Goldbach & Parity Papers, Lean 4.36.0 Tasks, and Toolkits

**`nap`** (`@CappuChira`)  
Public research portfolio · `leanprover/lean4:v4.36.0` · `mathlib4@fc4f59e5` · pure-stdlib Python 3 (`python -B -I`)

This repository collects standalone manuscripts, verified verification suites, Lean `v4.36.0` kernel certificates and open community task statements, and honest obstruction audits on integer ($\mathbb{Z}$) and finite-field ($\mathbb{F}_q[T]$) Goldbach, Möbius-in-AP, and parity problems. Items marked “Lean tasks open” have type-checked, `ci_v4`-accepted statements published on `www.goldbach.tech` awaiting community proofs; completed certificates compile directly under Lean `v4.36.0`.

---

## Integer Goldbach & Multiplicative Number Theory ($\mathbb{Z}$)

- [Uniform Cancellation of Möbius-Weighted Shifted Primes in Arithmetic Progressions (Anatomical–Selberg–Möbius $L^2$ Engine, `main.tex`)](03-z-mobius-ap-anatomical-l2/main.tex) · [README](03-z-mobius-ap-anatomical-l2/README.md) · [Verify (`22/22`)](03-z-mobius-ap-anatomical-l2/scripts/verify_all.py) · [Lean tasks open (5 lemmas, 31 pts)](03-z-mobius-ap-anatomical-l2/Lean/README.md)
  - Proves unconditionally (ineffective only via Siegel's theorem; fully effective under established RH & Dirichlet GRH) that $\sum_{1 \le q \le x^{1/2},\, (q,a)=1} \mu(q)(\psi(x;q,a) - x/\varphi(q)) \ll x(\log\log x)^{3/2}(\log x)^{-0.0602478\ldots}$ uniformly for all $1 \le |a| \le x$, extends to sliding narrow slivers up to $x^{1-\gamma}$ for every fixed $\gamma > 0$ ($\beta < 1 - \log 2$), and permanently retires Term I in binary Goldbach `1+1`.
- [Integer Goldbach Parity Toolkit v2.0 & Waves 1–7 Obstruction Ledger](04-z-parity-toolkit/README.md) · [Reports](04-z-parity-toolkit/reports/) · [Tests (`19/19`)](04-z-parity-toolkit/tests/) · [Lean tasks open (8 lemmas, 36 pts)](04-z-parity-toolkit/README.md#companion-open-lean-4360-tasks-wwwgoldbachtech)
  - Pure-stdlib diagnostic suite (anti-self-deception weight bench, exact-`Fraction` parity-gap engine, $\mathbb{F}_q[T] \to \mathbb{Z}$ transferability diagnostics) plus complete synthesis reports documenting the Waves 1–7 proved reductions and formally refuted dead ends.

## Finite-Field Function Rings ($\mathbb{F}_q[T]$)

- [Odd-Characteristic `ALL-CASE 66-Cell` Compact-Box Downward Push & Round 4 Operator-Norm Audit](01-odd-q-compact-box-lab/HANDOFF_GUIDE.md) · [Blueprint](01-odd-q-compact-box-lab/ODD_Q_COMPACT_BOX_BLUEPRINT.md) · [Round 4 + K01/K02 Audit (91 Lean 4.36 theorems)](01-odd-q-compact-box-lab/round4_plus_k01_k02_audit/SUMMARY_AND_AUDIT_REPORT.md) · [Lean](01-odd-q-compact-box-lab/lean/)
  - Includes Round 4 `Outer.md` O2 pointwise-in-$H$ operator-norm reduction (91 compiled Mathlib `fc4f59e5` theorems, `0 sorryAx`), honest refutation of the earlier `exp295` `(G2)` resonance shift at $d_2 \ge q$, 11 standalone zero-Mathlib Lean `v4.36.0` certificates (1,058 declarations), 307 Python probes (`Exp 1`–`Exp 309`), and 57 parallel $\mathbb{Z}$ fixed-even BV/shell-dual scripts.
- [Characteristic-2 $\mathbb{F}_2[T]$ Hasse-$e_2$ & `Part58` Parity Lab](02-char2-parity-lab/PARITY_INSPIRATION_REPORT.md) · [Lean](02-char2-parity-lab/lean/) · [Scripts](02-char2-parity-lab/scripts/)
  - Exact characteristic-2 Hasse-$e_2$ parity formula, logarithmic trace reciprocity, Walsh parity microscope, `Part58` hook-matrix cancellation and smooth momentum windows, Swan mod-8 discriminant verification, and 2 Lean `v4.36.0` certificates (10 theorems, Mathlib `fc4f59e5`).
- [Small Odd-Characteristic $\mathbb{F}_q[T]$ Sprint: Waves S19–S20 (`q = 5, 7`)](05-fq-odd-small-q-sprint/README.md) · [Wave S19 (`GL_n` Coxeter–Hecke)](05-fq-odd-small-q-sprint/wave_s19_gln_coxeter_hecke/S19_GLn_COXETER_HECKE_REPORT.md) · [Wave S20 (`q`-VdC & Obstruction Atlas)](05-fq-odd-small-q-sprint/wave_s20_alien_mechanisms/S20_ALIEN_MECHANISMS_REPORT.md) · [Verify (`5/5 suites, 0 violations`)](05-fq-odd-small-q-sprint/wave_s20_alien_mechanisms/scripts/verify_s20_alien_mechanisms.py)
  - Proves the `2n - 3` Coxeter–Hecke spectral collapse and exact near-Steinberg circularity (`S19`), plus an unconditional elementary power-saving $k$-point Chowla theorem on smooth-derivative $\mathcal{S}_{p,\varepsilon}(n)$ for every fixed odd prime $p \ge 3$ (incl. $q = 5, 7$) via iterated $q$-van der Corput on Frobenius fibers alongside 5 verified structural obstruction theorems `T2`–`T6` (`S20`).

---

## Quick Verification & Reproduction

```sh
# 1. Verify the Anatomical-Selberg-Mobius L^2 flagship paper suite (22/22 PASS)
python -B -I 03-z-mobius-ap-anatomical-l2/scripts/verify_all.py

# 2. Verify the Z-parity toolkit v2.0 unit tests (19/19 OK)
cd 04-z-parity-toolkit && python -B -I -m unittest discover -s tests -v

# 3. Verify all 11 zero-Mathlib Lean 4.36.0 certificates
for f in 01-odd-q-compact-box-lab/lean/*.lean; do lean "$f"; done

# 4. Verify Wave S20 smooth-derivative q-VdC & structural obstruction atlas (5/5 suites, 0 violations)
python -B -I 05-fq-odd-small-q-sprint/wave_s20_alien_mechanisms/scripts/verify_s20_alien_mechanisms.py
```

---

## Epistemic Calibration & Related Public Work

- **Classical RH and Dirichlet GRH**: Treated per 2026 status as established (Levent Alpöge, Nov 2026; Lean FRO / Mathlib Initiative confirmed compilation under standard axioms; journal peer review pending). Third-party Lean repositories passing `DirichletGRH` explicitly do so because Alpöge's formalization is not yet merged into Mathlib.
- **Related Chowla / Goldbach Benchmarks**: `openai/math` Family 007 (fixed-shift $k=2$ ordinary Chowla over $\mathbb{Z}$, $O(X/(\log X)^c)$), `Vlado-V/ordinary-chowla` (fixed-shift arbitrary-$k$ ordinary Chowla over $\mathbb{Z}$ under GRH, qualitative $o(N)$), `Visio-Vanitas/goldbach-chowla` (Theorem C: $\widetilde{M}_1(N) \ll_\varepsilon N/(\log N)^{1/2-\varepsilon}$ under GRH), and `429349613/fq-char3-two-point-chowla` (fixed minimal odd field $\mathbb{F}_3[T]$).
- **Evidence Discipline**: Every research report distinguishes rigorously proved statements (`[T]`), finite-$N$ diagnostics (`[N]`, never claimed as asymptotic proofs), and refuted obstructions (`[X]`).

## License

MIT License — Copyright (c) 2026 `nap` (`@CappuChira`).
