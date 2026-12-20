# Integer Goldbach Parity Toolkit v2.0 & Waves 1–7 Obstruction Ledger

- **Author**: `nap`
- **Dependencies**: Pure Python 3.10+ standard library (`python -B -I`)
- **Boundary Notice**: All finite-$N$ diagnostics in this module are used strictly for structural calibration, self-deception guarding, and falsification — **never** as asymptotic proofs.

## Quick Start

From `04-z-parity-toolkit/`:

```sh
# Run unit tests (19/19 OK)
python -B -I -m unittest discover -s tests -v

# Built-in toolkit selftest
python -B -I -m z_parity_kit selftest

# Tool 1: anti-self-deception weight & parity-adversary benchmark
python -B -I -m z_parity_kit bench --max-n 200000

# Tool 2: cutoff parity gap, Type-II budget & exact Fraction dual witness
python -B -I -m z_parity_kit gap --alpha 0.49 --theta 0.999 --band-b 0.495 --eta 0.5

# Tool 3: F_q[T] -> Z transferability diagnostic
python -B -I -m z_parity_kit transfer
```

## Research Reports (`reports/`)

- [`WAVE2_T1_REPORT.md`](reports/WAVE2_T1_REPORT.md) — Primary-source audit of `Visio-Vanitas/goldbach-chowla` (`Theorem C`), exact `d | (b-a)` & `b_2' | (c'-c)` modulus collapse, Heath-Brown `k=2..6` exact floor `theta_req = 2/3`, and the exact single missing hyperbola theorem separating Goldbach–Chowla from binary Goldbach `1+1`.
- [`WAVE3_SYNTHESIS.md`](reports/WAVE3_SYNTHESIS.md) — Route 3 signed operators & high-frequency minor arcs: refuting separable weights, target shifts, multiplicative dilations, reflection/Hilbert/pure-`a` projections, fixed-`q` Jacobi norms, and Bourgain `L^p` bulk shaving; isolating the razor-thin top `q`-sliver `[N^{1/2}/(log N)^2, N^{1/2}]`.
- [`WAVE4_SYNTHESIS.md`](reports/WAVE4_SYNTHESIS.md) — Splitting the top sliver into Term I (parity-immune, `4.8%` finite-$N$) and Term II (`I_q^{np}`, `95.4%`, `coh = 1.000` on primes), plus forensic transfer audit of `hexagon:2612.03481v3`.
- [`WAVE5_SYNTHESIS.md`](reports/WAVE5_SYNTHESIS.md) — Exact `(2, 2)` Euler-Beta curve support & CFZ `0/1/2`-swap vanishing (`4,686` zeros), phase transition at `sigma_crit = 2 - log(2)/log(C)`, Autonne–Takagi `coh = +-1` obstruction, and exact minimal `E(X) = 0` moment (`M_4 < X^4`).
- [`WAVE6_SYNTHESIS.md`](reports/WAVE6_SYNTHESIS.md) — Discovery and hostile red-team reconciliation (`0 FATAL`, `10` fixable subtleties all repaired) of the **Anatomical–Selberg–Möbius `L^2` Engine** closing Term I unconditionally.
- [`WAVE7_SYNTHESIS.md`](reports/WAVE7_SYNTHESIS.md) — Shipping the flagship manuscript (`../03-z-mobius-ap-anatomical-l2/`) and 5 Lean 4.36.0 tasks, proving `E(X) << X^{1/2} L^3` baseline, isolating `99.25%–100.67%` of `f_adv` inside `I_sliver^{np}(S_II, S_II)`, and establishing the Kronecker variational floor `>= 1/3` for 2-variable bilinear mollifiers.

## Companion Open Lean 4.36.0 Tasks (`www.goldbach.tech`)

Earlier toolkit batch (`desk: goldbach`, `route_id: z-parity-spectral-and-hyperbola-toolkit`, `36` pts total, `8/8` `ci_v4` accepted, `status=open`):

| Task ID | Difficulty | Points | `statement_sha256` | Direct Link |
| :--- | :---: | :---: | :--- | :--- |
| `L-goldbach-zpar-k4-fourth-moment-holder` | Medium | 6 | `ecc788c888834dc071807b5657887081cda871e1320ca2dd9f6a5f584b04a653` | [Open](https://www.goldbach.tech/?lang=zh&lemma=L-goldbach-zpar-k4-fourth-moment-holder) |
| `L-goldbach-zpar-cutoff-tie-and-rat-witness` | Simple | 1 | `956e1d60e2661d839b72bb4400c5a9a0dcdf636cdb19e6538caffff89ca589b0` | [Open](https://www.goldbach.tech/?lang=zh&lemma=L-goldbach-zpar-cutoff-tie-and-rat-witness) |
| `L-goldbach-zpar-mb-exact-hyperbola-split` | Medium | 5 | `61ac7c5eb8cded5aa5f20f7e10e3d7bb352782a165e9f021ff52c6de9315c8b6` | [Open](https://www.goldbach.tech/?lang=zh&lemma=L-goldbach-zpar-mb-exact-hyperbola-split) |
| `L-goldbach-zpar-mb-f2-shift-and-region1-cs` | Simple | 1 | `ee19783b3ef3fcbaa8e989e8f2affb51846337fcbdf98c1adae124defbc304db` | [Open](https://www.goldbach.tech/?lang=zh&lemma=L-goldbach-zpar-mb-f2-shift-and-region1-cs) |
| `L-goldbach-zpar-s6-unbalanced-and-chi-squareout` | Medium | 6 | `65dedf262bf247b7b2f2ccb66f017aea630604a8ef830d4a835c4286ec0797de` | [Open](https://www.goldbach.tech/?lang=zh&lemma=L-goldbach-zpar-s6-unbalanced-and-chi-squareout) |
| `L-goldbach-zpar-ks-kuznetsov-and-ramanujan-orth` | Medium | 6 | `27544f438d931b3e576671c253d163d689229caa45958e2168c43b3e134bd03d` | [Open](https://www.goldbach.tech/?lang=zh&lemma=L-goldbach-zpar-ks-kuznetsov-and-ramanujan-orth) |
| `L-goldbach-zpar-gaussian-sphere-64-multiplicity` | Medium | 6 | `54b2ab739b6608a29a5f7a4ddd8315b4f75bf8a32964bb242cea351e38867f4e` | [Open](https://www.goldbach.tech/?lang=zh&lemma=L-goldbach-zpar-gaussian-sphere-64-multiplicity) |
| `L-goldbach-zpar-fejer-kernel-nonneg-and-tail` | Medium | 5 | `c6228e7e5ec39db71c83809d2eb43f1d2b412122f6c80fb8549e558a054e0d06` | [Open](https://www.goldbach.tech/?lang=zh&lemma=L-goldbach-zpar-fejer-kernel-nonneg-and-tail) |

## Summary of Proved Results vs. Formally Refuted Obstructions (Waves 1–7)

| Category | Status | Key Highlights |
| :--- | :---: | :--- |
| Term I: `sum_{q<=x^{1/2}, (q,a)=1} mu(q)(psi(x;q,a) - x/phi(q))` | **Proved** | Unconditional `O(x (log log x)^{3/2} (log x)^{-0.060248})` uniformly in `1 <= |a| <= x`, plus sliding slivers to `x^{1-gamma}` (`beta < 1 - log 2`). See `../03-z-mobius-ap-anatomical-l2/`. |
| Separable weights, signed target shifts, mult. dilations, reflection/Hilbert/pure-`a`, fixed-`q` Jacobi norms, Bourgain `L^p` bulk shaving | **Refuted** | Exact walls logged across Waves 3–5 (`DE-Z-32`..`DE-Z-38`). |
| `q`-Poisson/Large Sieve/generic Kuznetsov on `I_q^{np}`, classical `1/L` mollifiers, `hexagon:2612.03481v3` Frobenius/Betti/`K_4` transfer to `Z` | **Refuted** | Exact obstructions logged in Wave 4 (`DE-Z-39`..`DE-Z-42`). |
| Single-`N_0` `N`-independence (Takagi `coh = +-1`), Hecke target dilations `R(dN)`, Hausdorff–Young `2k`-th moments, 2-variable bilinear mollifiers | **Refuted** | Exact proofs logged in Waves 5 & 7 (`DE-Z-43`..`DE-Z-51`). |
| Open Frontier: Route 2 (`sum_{b<=N^c} (log b) M_tilde_b(N)`) & `a=N` AP level (`66/107 -> 2/3`) & `I_sliver^{np}(S_II, S_II)` | **Open** | Active focus of ongoing research beyond Wave 7. |

## License

MIT License — Copyright (c) 2026 `nap`.
