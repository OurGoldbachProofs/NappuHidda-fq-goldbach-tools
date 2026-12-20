# Wave 4 Synthesis — Plan B (`/goal`): Cracking the `q ~ N^{1/2}` Sliver & Dissecting `hexagon:2612.03481v3`

**Author**: `nap`  
**Date**: `2026-12-20`  
**Status**: All 4 parallel prongs exited `0` with all built-in self-tests passing, UTF-8 without BOM + LF-only, zero PII, `lean_fq_goldbach_full` untouched.

---

## 1. The Decisive Structural Discovery of Wave 4

Wave 4 cleanly split the remaining razor-thin `q ~ N^{1/2}` sliver of integer binary Goldbach (`1+1`) into **two completely unequal pieces** — one **immune to the parity adversary**, and one **containing 95.4%–95.6% of the parity adversary**:

| Sliver Component | Share of `f_adv` Wave (`N=65536` / `16384`) | Parity-Adversary Status | Current Proof Status |
| :--- | :---: | :--- | :--- |
| **Term I**: `sum_{q ~ N^{1/2}} mu(q)(psi(N;q,N) - N/phi(q))` (`I_q^{0,np}`) | **`4.8%`** (`-0.0353 N`; `0%` asymptotic!) | **IMMUNE `[T]`/`[N]`** (`adv - lam` is pure `O(N^{3/4+eps})` Liouville–Pólya residue bias, within `[-0.88 sigma, +0.67 sigma]`) | **Nearly open (`[C]`/`[X]`)**: `z`-rough moduli close unconditionally `[T]`; `Lemma 6.5` peeling (`2612.03481v3`) peels `88.4%–95.7%` into pure Type-I (`d <= N^{0.225}`). Blocked off-the-shelf by (1) growing residue `a = N` vs fixed `a = O(1)` in BFI/Maynard I–II, and (2) `35/320` missed `HB(5)` boxes (incl. `tau_2..tau_5`) under uniform-in-`a` Maynard III (`1/10, 4/10`). |
| **Term II**: Non-principal off-diagonal Jacobi zero sum `I_q^{np}` | **`95.4%`** (`-0.7058 N`, `coh = 0.9985–1.0000`) | **CORE PARITY BARRIER `[X]`** (`Lambda coh = 0.0026`, `f_coin coh = 0.1197`, `f_adv coh = 1.0000` on primes/sqf!) | **Sharpest open target in all of `1+1`**: needs only `(log N)^{1+eps}` saving out of `N^{1/4}` headroom. Closed against `q`-Poisson/Large Sieve/generic Kuznetsov (`DE-Z-39`), closed against classical `1/L` mollifiers (`DE-Z-40`, `95.6%` of `f_adv` stays in `I(rem, f_adv)`), and untouched by `hexagon:2612.03481v3` (`DE-Z-42`). |

---

## 2. Exact Verified Results by Prong

1. **Prong A — Multi-`q` Jacobi Coupling (`PRONGA_REPORT.md`, `10/10 PASS`)**:
   - Exact `q`-side Möbius/Poisson opening produces two cancelling `+-0.216 N^{3/2}` walls (`d <= 64` vs `d > 64`) hiding the `-0.8122 N` spike at `N = 65536`.
   - Exact `Fraction` budgets confirm smooth Type-I double Poisson + level-1 DI82 Kuznetsov reaches `N^{1+eps}` at `alpha = 1/2` (missing `L^{1+eps}` by `N^eps` and failing on `a_m = mu(m)`).
   - Discovered the dramatic **cross-`q` coherence dichotomy** on `I_q^{np}` (`N = 65536`): `Lambda = 0.0026`, `f_coin = 0.1197`, **`f_adv = 0.9985` (`1.0000` on prime/sqf `q`)**, holding equally under Heath-Brown's smooth `delta`-method sliver.

2. **Prong B — `mu(q)` Complementary Slice Audit (`PRONGB_REPORT.md`, `10/10 PASS`)**:
   - Verified `HB(k)` on `mu(q)` (`k=2..5`, `0` mismatches below `p_next(z)^k`).
   - Proved **prime-peeling reduction `[T]`**: all `z`-rough moduli (`z = exp((log N)^{1/2})` or `N^eta`) close to `o(N)`.
   - Audited BFI (1986), Maynard I/II/III (2020), Lichtman (2023), and Assing–Blomer–Li (2021) for `a = N`: proved BFI/Maynard I–II require `a = O(1)`, uniform Maynard III misses `35/320` `HB(5)` boxes (incl. `tau_2..tau_5`), and ABL (2021) covers only pure single-smooth `tau_2` (not `tau_3, tau_4` or twisted smooth slices).
   - Proved `T_slice` is immune to `f_adv`: 100% of the small negative shift (`-0.0399` to `-0.0740 N`) matches the exact Hardy–Littlewood Liouville–Pólya `s = 1/2` bias (`[-0.88 sigma, +0.67 sigma]`).

3. **Prong C — `hexagon:2612.03481v3` Forensic Audit (`PRONGC_REPORT.md`, commit `d994ebab`)**:
   - Caught stale numbers in `derivation_zh.md` vs `v3` `main.tex` / `claim_ledger.md` (`E(q) <= 0.00389`, `q >= 1087` closed, `189` odd fields open).
   - **Clean pure-ring transfers `[T]`**: `Lemma 6.5` short-divisor long-prime peeling `W_T(q) = -sum_{d|q, d<=T} (mu*mu)(d)` (`88.42%–95.65%` peeled into pure Type-I `d <= N^{0.225}`, leaving `tilde_mu_T` strictly `N^{0.275}`-smooth), `Thm 6.8(2)` Hyperbola Wing, `Prop 6.6(2)` Collision-CRT identity (`H = N^{1-eps}` only), and local `Kl_2 otimes f^* Kl_2`.
   - **Dead on `Z` `[X]`**: Frobenius/Cartier/`d/dT`, `Sawin (2024)` `S_n` Betti bounds, `K_4` ultrametric bootstrap (`t=0 => tau_full=0` at `(1/2,1/2)`), global `Kl_3`, `Prop 6.6(1)` exact zero, and lower triangle at `d_1 d_2 ~ N`.

4. **Prong D — Mollified Jacobi FE `tau`-Cancellation (`PRONGD_REPORT.md`, `100% PASS`)**:
   - Proved exact all-4-parity `tau`-cancellation identity `W_q eps(chi_1) eps(chi_2) = i^{a_1+a_2} (q/phi(q)^2) c_q(N; chi_1 chi_2)` (err `<= 5.44e-14`) and corrected the cross-term identity (err `1.33e-14`).
   - Closed `I_main^{zz}` at `N^{(1+vartheta)/2} L^4` and `I_cross^{zz}` at `N^{(3+vartheta)/4} L^3`.
   - Proved exact no-go on classical `1/L` mollifiers: `Res_{s=rho} R_X = 1` preserves 100% of zeros, optimal Selberg mollifier hits `h_opt(A, vartheta) = (e^{2A}-e^A)/(e^{A vartheta}-1) >= 1/vartheta >= 1`, and **`95.6%` of the `f_adv` spike stays in `I(rem, f_adv)`** at `N = 16,384`.

---

## 3. Deliverables Table
| Prong | Script (`exit 0`) | Runtime | Self-Tests | Report |
| :--- | :--- | ---: | :--- | :--- |
| Prong A (Multi-`q` Jacobi / Kuznetsov) | `prongA_multiq_jacobi/scripts/exp_w4a_multiq_jacobi.py` | `100.0s` | `10/10 PASS` | `PRONGA_REPORT.md` |
| Prong B (`mu(q)` Slice & `a=N` Audit) | `prongB_mu_slice/scripts/exp_w4b_mu_slice.py` | `3.3s` | `10/10 PASS` | `PRONGB_REPORT.md` |
| Prong C (`2612.03481v3` Transfer Audit) | `prongC_fq_2612_03481_transfer/scripts/exp_w4c_fq_to_z_transfer.py` | `4.4s` | `100% PASS` | `PRONGC_REPORT.md` |
| Prong D (Mollified Jacobi `tau`-Cancel) | `prongD_mollified_jacobi/scripts/exp_w4d_mollified_jacobi.py` | `3.1s` | `100% PASS` | `PRONGD_REPORT.md` |

New KB entries: `DE-Z-39` through `DE-Z-42` (total **`70`** dead ends) and `RB-Z-18` through `RB-Z-20` (total **`28`** route barriers).
