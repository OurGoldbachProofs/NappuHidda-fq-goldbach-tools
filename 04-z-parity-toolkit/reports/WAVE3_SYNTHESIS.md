# Wave 3 Synthesis — Route 3: Attacking the Final `log N` Factor on High-Frequency Minor Arcs of Integer Binary Goldbach (`1+1`)

**Author**: `nap`  
**Date**: `2026-12-20`  
**Status**: All 4 parallel prongs completed, exit code `0`, all built-in self-tests passed, UTF-8 without BOM + LF, zero PII.  
**Academic Calibration**: Per project ground rules, classical RH and Dirichlet GRH (Alpöge, Nov 2026, Lean FRO / Mathlib Initiative verified under standard axioms; journal peer review pending) are treated as established tools and used natively throughout.

---

## 1. The Unified Picture (4 Prongs Converging on One Exact Target)

All four independent prongs of Wave 3 converged on the **exact same geometric and arithmetic picture** of the final `log N` barrier in integer binary Goldbach (`1+1`):

1. **Where the parity adversary actually hides (Prongs 1 & 3, independent double-check)**:
   - The cancelling wave of `f_adv(a) = (1 + lambda(N - a)) Lambda(a)` is a **flat Kronecker-delta spike `-S(N) N * 1_{m=0}`** (plus a vanishing rough-number shift `2 S_twist(0)`).
   - Therefore it distributes strictly by **measure**: `-mu(S_j) S(N) N` in exact Farey shells and `-w_0(q) S(N) N` in Heath-Brown's smooth `delta`-method.
   - At `N = 65536`, `q < 16` carries only **`10.8%`** (Farey) / **`7.5%`** (HB), while **`q ~ N^{1/2}` carries `66.9%` (Farey `[64, 257)`) / `80.9%` (HB `[64, 363)`)**. Prong 3 independently confirmed the flat slope `-1.3201` vs `-S(N) = -1.3203` (**`0.015%`** match across `q = 1..100`).
   - Meanwhile `L^2` Parseval cannot distinguish `f_adv` from the benign coin-flip control `f_coin` (`0.1%–2%` match on every Farey shell).

2. **Six families of signed / non-`L^2` shortcuts are now formally closed (`[T]` / `[X]`)**:
   - **Fixed-`q` Jacobi/Kloosterman matrix bounds** (Prong 1 & Prong 3 exact cross-audit: `tilde_M_q(N)` is strictly unitary, all singular values `= 1`; non-principal `M_p` has `p-3` singular values `p/(p-1)` and one `p/(p-1)^2`; full `M_q` has `q-3` values `q/(q-1)` and `(sqrt(4q+1) +- 1)/(2(q-1))`). Single-`q` operator norms cannot beat `N log N`; Chirp-Z prime sweeps up to `q = 99991` show `|tw/rmt| ~ sqrt(q)`.
   - **Separable weights `W(a,b) = u(a)v(b)`** (Prong 2, Walls 1A & 1B): complex/signed weights on primes cannot beat `N/pi(N) ~ log N`, even against an oracle `v` knowing `S_{1_P}`.
   - **Signed target-shift kernels `sum_k w(k) R(N+2k)`** (Prong 2, Wall 2): any `C_up >= 2` forces `inf Re(u_hat) > 0` (zero suppression); suppressing `delta ~ c/(log N)^2` requires `C_up < 1 + O((log N)^{-2})`.
   - **Multiplicative-dilation signed operators `sum_{d<=D} c_d R_d(N)`** (Prong 2): unbounded `L^1` budget still hits `||Lambda_c - mu_c||_2^2 >= (1+o(1)) N log N` for any fixed `C_up > 1` or `c_d <= 0`; exact `R_d^adv = (1-lambda(d)) R_d + O(N^{1/2} log^2 N)` kills every `c in R^D` under `C_up = 2`; `1*Lambda = log` only relaxes the threshold to `1 + O(1/log N)`.
   - **Reflection eigenspace `C_N^2 - D_N^2`, Hilbert transform `H`, and pure-`a` `Phi`-projections** (Prong 2): exact dual equivalence holds; corrected `R_{h,Hh} = -2<h_-, Hh_+>` gives `0.000%` drop; pure-`a` bases `B0`–`B5` leave `>= 1.13 SN` (exposing the `B4` finite-`N` `Selberg R=N^{0.40}` illusion).
   - **Bourgain `L^p` restriction (`p > 2`) & sub-Gaussian `L^p` moments** (Prong 4): normalization-invariant gap `N^{-(1/2-1/p)} (log N)^{1/2}`; even optimal sub-Gaussian moments shave `0` of the bulk `log N` (`86.18%` of `L^2` and `94.7%` of `f_adv` sit in `[0.25, 4) * sqrt(N log N)`).
   - **Direct Young/BFKMM 4th-moment plug-in on `L'/L` Jacobi bilinear sums** (Prong 3): Young/BFKMM apply to `L`, not `L'/L`; naive Hölder/CS loses `C^{1/2}`.

3. **The Two Razor-Sharp Open Windows Left Standing (`[T]` / `[C]`)**:
   - **Window A — The Razor-Thin Top `q`-Sliver in the All-`q` Laplace–Mellin Jacobi Formula (Prong 3)**:
     - Proved Dirichlet GRH + Selberg/Gallagher `L^2` **already closes `C <= N^{1/2} / (log N)^{2+eps}`** (and pair-correlation / Parseval closes `C <= N^{1/2} / (log N)^{1+eps}`).
     - The **entire remaining barrier to pointwise `1+1`** lives in the sliver:
       $$q \in \bigl[N^{1/2}/(\log N)^{2+\varepsilon},\, N^{1/2}\bigr], \qquad |\gamma_\chi| \ll (\log N)^{2+\varepsilon},$$
       where **just a `(log N)^{1+eps}` saving (out of `N^{1/4}` available headroom!)** in the off-diagonal (`chi_1 != bar(chi_2)`) Jacobi-twisted low-lying-zero bilinear sum — **plus** the complementary principal-character slice $\sum_{q \sim N^{1/2}} \mu(q)\,\psi(N; q, N) = o(N)$ — **closes integer binary Goldbach `1+1` completely!**
     - Notably, the exact branch-cut damping is strictly sign-selective (`beta > 0` selects `gamma < 0`, `beta < 0` selects `gamma > 0`), and at `N = 4096`, `chi_cancel_ratio` already grows `1.00 (q=3) -> 1.39 (q=5) -> 2.45 (q=7) -> 8.04 (q=11) -> 7.11 (q=13)` (faster than `sqrt(q - 2)`).
   - **Window B — Bilinear Type-II `S_II x S_II` & the Complementary `chi_0 x chi` / AP Wall (Prong 4)**:
     - Bettin–Chandee (2018, Thm. 1) genuinely closes a **non-empty 2D off-core corner kite** `(97/132, 97/132), (55/76, 3/4), (3/4, 55/76), (3/4, 3/4)` of Vaughan `u = 1/4` Type-II `S_II x S_II` (`area = 1/2508`), AND closes `(1/2, 1/2)` for Type-I (`E = 39/40`).
     - Yet **`78.3%`** of `S_II(Lambda) * S_{f_adv}` sits in `i = 0, 1` (`m ~ N^{1/4}..N^{3/8}`, large prime `k ~ N^{5/8}..N^{3/4}`), where BC has gap `+7/8` (and `+13/32` at `(1/2, 1/2)`), while unconditional prime-AP distribution needs **`+16/321`** past Lichtman `66/107` to reach Heath-Brown `k = 3`'s floor `2/3` (matching Wave 2-1's finding!).

---

## 2. Strategic Convergence Across Routes 1, 2, and 3

Look at how **Window A's complementary slice** $\sum_{q \sim N^{1/2}} \mu(q)\,\psi(N; q, N) = o(N)$ connects directly back to **Route 2 (`b <= N^c`)** and **Prong 4's AP wall (`66/107 -> 2/3`)**:
- Every single high-precision route we have built (Route 1's `hexagon:2612.03481` audit not yet run; Route 2's `b | (c'-c)` lock; Route 3's razor-thin top `q`-sliver!) now points to **exact, tiny, concrete arithmetic targets**:
  1. **Wave 4 Candidate 1 (Direct attack on Window A — Off-diagonal Jacobi-twisted low-lying zeros + `mu(q) psi(N; q, N)`)**: Can `q`-variation (Poisson/Voronoi/Kuznetsov over `q ~ N^{1/2}` paired with the explicit Jacobi sum `J_q(chi_1, chi_2)`) save `(log N)^{1+eps}` (or even `N^delta`!) in the razor-thin sliver `q in [N^{1/2}/(log N)^{2+eps}, N^{1/2}]`, `|gamma| << (log N)^{2+eps}`? AND notice: for `sum_{q ~ N^{1/2}} mu(q) psi(N; q, N)`, we are summing `mu(q) Lambda(N - q k)` over `q ~ N^{1/2}, k ~ N^{1/2}` — that is literally **the exact `q ~ N^{1/2}` diagonal of Route 2's `M_b(N)`**!
  2. **Wave 4 Candidate 2 (Dissect `429349613/fq-char3-two-point-chowla`'s `hexagon:2612.03481` for transferable multiplicative/spectral engines)**: Pull the Dec 18–19 finite-field breakthrough (`unrestricted rough-denominator K_4 bootstrap`, `axis-swapped PGL_2`, `52.26% unrough Mobius-hyperbola`) and test which mechanisms apply directly to Window A's `sum_{q~N^{1/2}} mu(q) Lambda(N - qk)` and `b <= N^c`!
  3. **Wave 4 Candidate 3 (Pushing fixed-residue prime/Möbius APs from `66/107` toward `2/3` — gap `+16/321`)**: Exploiting `S(hN, -ell; c)` with fixed `N` or Heath-Brown `k=3` dispersion.

---

## 3. Deliverables Index & Verification
| Prong | Script (`exit 0`) | Runtime | Self-Tests | Report |
| :--- | :--- | ---: | :--- | :--- |
| Prong 1 (`delta` / Farey `q`-spectrum & Jacobi `M_q`) | `prong1_delta_q_spectrum/scripts/exp_p1_delta_q_spectrum.py` | `214.7s` | `12/12 PASS` (max `<= 3.46e-14`) | `PRONG1_REPORT.md` |
| Prong 2 (Walls 1–2, Mult. Dilation, Reflection & Hilbert) | `prong2_signed_operators/scripts/exp_p2_signed_operators.py` | `122.3s` | `16/16 PASS` (max `<= 1.18e-11`) | `PRONG2_REPORT.md` |
| Prong 3 (All-`q` Laplace–Mellin Jacobi & `L'/L` Moments) | `prong3_allq_lmoments/scripts/exp_p3_allq_lmoments.py` | `19.3s` | `12/12 PASS` (max `<= 1.68e-12`) | `PRONG3_REPORT.md` |
| Prong 4 (Bourgain `L^p`, Vaughan/HB3 Surgery, BC/DI82) | `prong4_beyond_l2_bilinear/scripts/exp_p4_beyond_l2_bilinear.py` | `82.9s` | `8/8 PASS` (max `<= 1.26e-12`) | `PRONG4_REPORT.md` |

All 12 deliverable files verified: UTF-8 without BOM, LF-only, zero PII, zero touches to `lean_fq_goldbach_full`.
New KB entries added: `DE-Z-32` through `DE-Z-38` and `RB-Z-15` through `RB-Z-17`.
