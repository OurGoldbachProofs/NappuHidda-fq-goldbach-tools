# Lean 4.36.0 Formalization Statements — Anatomical–Selberg–Möbius $L^2$ Engine

- **Author**: `nap`
- **Target Toolchain**: `leanprover/lean4:v4.36.0` + `mathlib4@fc4f59e5`
- **Source Paper**: [`../main.tex`](../main.tex)
- **Community Platform**: `https://www.goldbach.tech` (`desk: goldbach`, `route_id: z-anatomical-selberg-mobius-l2`)
- **Total Initial Points**: `31` (`1` simple, `3` medium, `1` hard)

> **Honest Verification Status**: The 5 declarations in [`Statements.lean`](Statements.lean) are **open community formalization tasks** (proof bodies are `sorry` placeholders in the statement bundle). Each statement itself is pure Mathlib (no `open`, no custom axioms, no private imports), passed local Lean `v4.36.0` + Mathlib type elaboration with `0` errors, passed `ci_v4` server statement verification (`accepted`), and passed full readback with `0` mismatches. None of the 5 proofs is marked completed yet.

## Published Open Tasks (`www.goldbach.tech`)

| # | Task ID | Difficulty | Points | Status | `statement_sha256` | Direct Link |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| 1 | `L-goldbach-asm-gcd-split-l2-mobius` | Medium | 5 | `open` | `7ab427527b860ac65aefdfa4cd4a10f286299aa3e0965a9a92ff9f61152ccb17` | [Open on goldbach.tech](https://www.goldbach.tech/?lang=zh&lemma=L-goldbach-asm-gcd-split-l2-mobius) |
| 2 | `L-goldbach-asm-selberg-qd-square-divisors` | Hard | 15 | `open` | `4e91823795897a9dded3e7278bfe2323d9068cebb9efb76bdc7709ebcdb054a1` | [Open on goldbach.tech](https://www.goldbach.tech/?lang=zh&lemma=L-goldbach-asm-selberg-qd-square-divisors) |
| 3 | `L-goldbach-asm-alpha-rankin-balance` | Medium | 5 | `open` | `a9404b12c1d87ed600bfb73c65522d60f59b3ac79b6689cecc61d1acda901e72` | [Open on goldbach.tech](https://www.goldbach.tech/?lang=zh&lemma=L-goldbach-asm-alpha-rankin-balance) |
| 4 | `L-goldbach-asm-tau3-lcm-euler-bound` | Medium | 5 | `open` | `06975b2a6cf2306e5c5f63ef5f089f8cfdcbe1ff8cf91849fc751833def09f1e` | [Open on goldbach.tech](https://www.goldbach.tech/?lang=zh&lemma=L-goldbach-asm-tau3-lcm-euler-bound) |
| 5 | `L-goldbach-asm-omega-rankin-tails` | Simple | 1 | `open` | `2cd01c4d79a3c4b481b6c6c17d9638227cbc4b44259be0cd941efb91af7641f3` | [Open on goldbach.tech](https://www.goldbach.tech/?lang=zh&lemma=L-goldbach-asm-omega-rankin-tails) |

## What Each Lemma Covers

1. **`AsmGcdSplitL2Mobius`**: Exact gcd-split factorization of $(\sum_{Q_1 \le q \le Q_2, (q,N)=1, q \mid m} \mu(q))^2$ over coprime pairs $(s_1, s_2)$ with $g s_1 s_2 \mid m$.
2. **`AsmSelbergQdSquareDivisors`**: Exact square-of-divisors identity and upper bound $Q_D(L N) \le G_D(N)^{-1} (L/\varphi(L))^2$ for the optimal Selberg upper-bound sieve weights $y_e = \mu(e)/G_D(N)$ sifting $N - m$.
3. **`AsmAlphaRankinBalance`**: Existence, uniqueness, global optimality on $[1, 2]$, and tight rational enclosures for $\alpha^* \in (1.52961, 1.52962)$ and $\theta^* = \min(f_1(\alpha^*), f_2(\alpha^*)) \in (0.06024, 0.06025)$.
4. **`AsmTau3LcmEulerBound`**: Finite double sum bound comparing $\sum_{k_1, k_2 \le K} \mu(k_1)^2 \mu(k_2)^2 3^{\omega(\operatorname{lcm}(k_1,k_2))} / (\operatorname{lcm}(k_1,k_2)\varphi(k_1)\varphi(k_2))$ against its Euler product $\le 24$.
5. **`AsmOmegaRankinTails`**: Two-sided Rankin exponential tail inequalities for $\omega(n)$ on the threshold $\alpha L$ with $\alpha \in (1, 2)$.

## Local Statement Type-Check

Inside any Lean `v4.36.0` project pinned to `mathlib4@fc4f59e5`:

```sh
lake env lean Statements.lean
```

Expected output: `0` errors and `5` `declaration uses 'sorry'` warnings corresponding to the 5 open proof placeholders.
