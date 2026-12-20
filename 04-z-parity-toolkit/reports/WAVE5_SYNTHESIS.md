# Wave 5 Synthesis (`/goal`): Term-I 4/5 Closed, Exact `(2,2)` Phase Transition & `M_4 < X^4` Minimal Moment

**Author**: `nap`  
**Date**: `2026-12-20`  
**Status**: All 3 Wave 5 prongs exited `0` with all built-in self-tests passing, UTF-8 without BOM + LF-only, zero PII (1 absolute path reference sanitized in `W5P2_REPORT.md`), `lean_fq_goldbach_full` untouched.

---

## 1. Major Results Across the 3 Prongs

### Prong 1 — Term I (`mu(q)(psi(N;q,N) - N/phi(q))`): **4/5 Pieces Closed `[T]`**, Razor-Thin Polylog Deficit Remaining
- **Rigorously closed `[T]`** (both `[P_1=(log N)^{10}, P_2=exp((log N)^{1/2})]` and `[P_1, N^eta]`):
  1. Exceptional set `S_E` (`omega_{[P_1,P_2]}(q)=0`) via self-contained Selberg sieve + Rankin (`1/8 - 3/25 = 1/200 > 0`) + Montgomery–Vaughan Brun–Titchmarsh -> `O(N (log log N)^2 (log N)^{-1/2})` / `O_eta(N (log log N)^2 (log N)^{-1})`.
  2. Prime-power correction `S_pp` -> `O_eps(N^eps)`.
  3. Imprimitive-at-`p` piece `S_imp` via pointwise Dirichlet GRH -> `O(N (log N)^2 / P_1)`.
  4. Diagonal `p_1 = p_2` via elementary Brun–Titchmarsh -> `O(N log log N / sqrt(P_1 log P_1))`.
  5. Plus `C_err`, `B_1/B_2` `E(m)` parts, and explicit-formula `xi_1 = bar(xi_2)` diagonal.
- **Exact remaining deficit**:
  - Ramaré off-diagonal `p_1 != p_2`: `(log N)(log P)(log log N)^2` via `W_P(n)` swap + LS + GRH (where `p_1 != p_2` cancels identically under GRH!).
  - Direct conductor LS + CS baseline on top band `f in (Q_2/2, Q_2]`: **just `(log N)^{1/2}`** (`(log N)^{1/2} log log N` across `[Q_1, Q_2]`).
  - `DPR (2023)` blocked by `a = N` and `mu(q)`; asymptotic density of `Lemma 6.5` `W_{0.45}` is `log(1/0.55) = 0.5978` (leaving `40.22%` in `tilde_mu_T`).
- **Numerical check (`N = 200,000`)**: `Lambda off/bt` is `+0.00010` to `-0.00044` (`o/rms = +0.013` to `-0.031`, `o/tgt ~ 10^{-6}`).

### Prong 2 — Term II as `(2, 2)` Jacobi 2-Level Density & CFZ
- **Exact curve support `[T]`**: `B(1/2+ig_1, 1/2+ig_2) N^{i(g_1+g_2)}` lives strictly on `q^{u_1} + q^{u_2} = N` inside `(-inf, kappa)^2` with bulk at **`(2, 2)`** (`sigma_1 + sigma_2 = 4`).
- **Exact CFZ 0-/1-/2-swap = `0 + O(C^{-1})` `[T]`/`[C]`**: Exact Poisson + HL `p=q` local-factor identity prove `m = kq != 0` cancels `m = 0` identically (verified across **`4,686` Dirichlet zeros**, prime `q = 5..31`, decisively falsifying naive `m = 0`-only CFZ `+0.6397` at `sigma = 2.5`).
- **Sharp phase transition `[N]`**: Exact onset at `sigma_crit = 2 - log(2)/log(C)` (`1.8333` at `C=64`, `1.8571` at `C=128`). For `sigma <= 1.8`, `f_adv` is indistinguishable from noise (`coh = 0.014` at `N=4096`); crossing `1.9 -> 2.0` snaps `f_adv` directly to **`coh = 0.992` (`1.000` on primes)**!
- **Exact provable support gaps**: fixed-`q` orthog `sigma_1 + sigma_2 < 2` (gap `2`); hypothetical uniform DPR2023 `< 2236/1093` (gap `2136/1093`); `q`-avg `||M_q||_op` + LS hits `L^1` right at `(2, 2)`.

### Prong 3 — Hecke Rotation, Takagi `coh = +-1` & `16,384`-Target Extremes
- **Hecke unitary congruence `[T]`**: `M_q(dN) = D_d^* M_q(N) D_d^*` (`< 5.7e-14`), 3-fold obstruction `[X]` against target-dilation `R(dN)` combinations.
- **Autonne–Takagi factorization `[T]`/`[X]`**: Explicit `N`-independent, real, GRH-flat, Parseval-normalized vectors achieve **`coh = +-1.000000000000000`** at any single `N_0` (collapsing immediately to random-walk `0.2682` vs `1/sqrt(13) = 0.2774` on neighboring `N != N_0`), proving single-`N_0` `N`-independence vacuous.
- **Global extremes across `16,384` consecutive even `N` `[N]`**: Cross-window scaling exponent **`0.5044`** (matching `0.5000`); block maxima track Gaussian/Gumbel (`0.971–1.075`); `max|I|/(SN) = 0.07853` (`W1`), `0.03003` (`W2A`), `0.07199` (`W2B`).
- **Minimal `E(X) = 0` moment `[T]`**: `k = 1` fails (`E(X) <= L^2`); **`k = 2` (`M_4 = sum_{N in [X,2X]} |I_sliver(N)|^4 ~ X^3 L^4 < X^4`) is the exact minimal moment proving `E(X) = 0`** (`E(X) <= X^{-1} L^4 -> 0`), while Hausdorff–Young fails for every `k >= 1` (`X^{2k} L^{2k}`).

---

## 2. Deliverables Table
| Prong | Script (`exit 0`) | Runtime | Self-Tests | Report |
| :--- | :--- | ---: | :--- | :--- |
| Prong 1 (Term I Ramaré & Peeling) | `prong1_term1_proof/scripts/exp_w5p1_term1_proof.py` | `2.9s` | `12/12 PASS` | `W5P1_REPORT.md` |
| Prong 2 (`(2,2)` 2-Level Density & CFZ) | `prong2_two_level_cfz/scripts/exp_w5p2_two_level_cfz.py` | `87.2s` | `18/18 PASS` | `W5P2_REPORT.md` |
| Prong 3 (Hecke, Takagi & Extremes) | `prong3_hecke_n_indep/scripts/exp_w5p3_hecke_n_indep.py` | `341.3s` | `100% PASS` | `W5P3_REPORT.md` |

New KB entries: `DE-Z-43` through `DE-Z-45` (total **`73`** dead ends) and `RB-Z-21` through `RB-Z-23` (total **`31`** route barriers).
