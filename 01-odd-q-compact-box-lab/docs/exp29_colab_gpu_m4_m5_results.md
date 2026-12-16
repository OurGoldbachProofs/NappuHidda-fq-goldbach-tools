# Experiment 29 (`exp29`): Colab Exact `m = 4` & `m = 5` Sweep Report (`q = 3`, `n = 3m + 2`)

**Author:** `nap`
**Script:** `exp29_colab_gpu_m4_m5_sweep.py`
**Date:** `2026-12-14`

---

## 1. Colab Runtime Hardware & Execution Engine

- **Observed Colab Runtime Hardware:** `2`-vCPU `Intel(R) Xeon(R) CPU @ 2.20GHz` (`AVX2/FMA`), `12 GiB` RAM (`~11 GiB` available), `torch 2.14.1+cpu` (`cuda=False`), `g++ 13` with OpenMP, `scipy`, `numpy`. (`nvidia-smi: command not found` — CUDA GPU was not attached in the active Colab runtime.)
- **Execution Architecture:**
  - `M_glob` Kloosterman evaluation: compiled C++ OpenMP (`-O3 -march=native -fopenmp`) base-`243` `kl_y_vec` + exact Eisenstein-integer ($\mathbb{Z}[\omega_3]$) radix-`3` FFT (`0` floating-point FFT error) + C++ `FastF3Sieve(14)` + C++ OpenMP primal sum $\sum_{\deg A_0 \le m} \mu(F)\mu(F+1)$ check + `PyTorch float64` Gram accumulation, `Tr(G^3) = sum((G @ G) * G)`, 160-step full-reorthogonalized Lanczos (residual $\approx 1.1 \times 10^{-15}$), and exact $O(N_y^2)$ C++ 4-way trace decomposition (`Diag / 2-Eq / Conj / PureTriple`).
  - `W_avg / T_avg` (`m = 5`, `n = 17`, `243` monic $A_2$, `118,098` coprime pairs): C++ SWAR (`uint64_t` 3-bit-lane) distinct-degree factorizer + quadratic-reciprocity prime sieve across all `9,382` primes of degree $\le 10$ + multiplicative propagation over `88,573` monic polynomials of degree $\le 10$ + radix-`3` FFT.

---

## 2. Stage 1 — Exact `m = 1, 2, 3` Cross-Verification (`0` Mismatches)

All Stage 1 metrics match `exp19`, `exp21`, and `exp23` benchmarks to full reported precision (`0` mismatches on `Kl_2(0; G) == (-1)^{\omega(G)} == \mu(G)` and `Primal == Dual 3^{-2m} (1^T M_glob 1)`):

| `m` (`n`) | Matrix | Shape (`R x C`) | Exact Sum | `||M||_op` | `op/MP` | `CS_op / 3^{3m}` | `gap12` | `Tr2/MP` | `Tr(G^3)` | `Tr3/MP` | `(Tr3)^{1/6}` | `Diag%` | `2-Eq%` | `Conj%` | `PureTriple%` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `1` (`5`) | `ALL` | `18 x 9` | `21` | `36.43` | `1.0642` | `1.9080` | `1.841` | `1.3363` | `3.1202e+09` | `1.8558` | `38.23` | `36.6%` | `15.5%` | `45.53%` | `2.36%` |
| `1` (`5`) | `Piece A` | `12 x 9` | `12` | `36.07` | `1.0545` | `1.5425` | `1.992` | `1.4516` | `2.7712e+09` | `2.0745` | `37.48` | `33.9%` | `14.5%` | `48.53%` | `3.11%` |
| `1` (`5`) | `Piece B` | `6 x 9` | `9` | `15.50` | `0.8578` | `0.4688` | `2.035` | `0.9238` | `1.7374e+07` | `0.8717` | `16.09` | `27.8%` | `56.2%` | `6.36%` | `9.65%` |
| `1` (`5`) | `R = 1` | `6 x 9` | `6` | `34.73` | `1.2745` | `1.0502` | `16.750` | `2.6188` | `1.7548e+09` | `5.9496` | `34.73` | `24.6%` | `0.8%` | `74.59%` | `0.01%` |
| `1` (`5`) | `Strip` | `18 x 9` | `21` | `50.69` | `1.4809` | `2.6549` | `5.173` | `3.1478` | `1.7121e+10` | `10.1829` | `50.77` | `6.7%` | `27.4%` | `47.44%` | `18.46%` |
| `2` (`8`) | `ALL` | `162 x 81` | `132` | `782.42` | `1.0661` | `1.5178` | `1.008` | `1.1814` | `2.1046e+18` | `1.4581` | `1132.04` | `25.9%` | `55.3%` | `2.94%` | `15.85%` |
| `2` (`8`) | `Piece A` | `105 x 81` | `159` | `709.31` | `1.0692` | `1.1078` | `1.016` | `1.1846` | `9.3807e+17` | `1.4824` | `989.40` | `18.0%` | `54.1%` | `6.15%` | `21.83%` |
| `2` (`8`) | `Piece B` | `57 x 81` | `-27` | `580.72` | `1.0809` | `0.6682` | `1.000` | `1.3088` | `2.3257e+17` | `1.7160` | `784.20` | `10.2%` | `50.7%` | `8.26%` | `30.77%` |
| `2` (`8`) | `R = 1` | `24 x 81` | `96` | `601.62` | `0.9311` | `0.4492` | `1.082` | `0.9788` | `2.3803e+17` | `0.9353` | `787.24` | `5.6%` | `47.3%` | `5.56%` | `41.48%` |
| `2` (`8`) | `Strip` | `162 x 81` | `132` | `987.72` | `1.3459` | `1.9161` | `1.172` | `1.8418` | `4.8863e+18` | `3.3854` | `1302.66` | `11.2%` | `24.0%` | `57.43%` | `7.45%` |
| `3` (`11`) | `ALL` | `1458 x 729` | `-318` | `12975.73` | `1.1283` | `0.9323` | `1.021` | `1.1495` | `2.5934e+26` | `1.3790` | `25252.98` | `26.7%` | `56.8%` | `0.61%` | `15.86%` |
| `3` (`11`) | `Piece A` | `870 x 729` | `-606` | `11592.80` | `1.0942` | `0.6434` | `1.019` | `1.1606` | `1.2225e+26` | `1.3847` | `22277.97` | `17.4%` | `58.0%` | `0.51%` | `24.07%` |
| `3` (`11`) | `Piece B` | `564 x 729` | `270` | `9949.77` | `1.2322` | `0.4446` | `1.056` | `1.3098` | `2.5759e+25` | `1.8315` | `17185.26` | `8.6%` | `50.2%` | `0.93%` | `40.26%` |
| `3` (`11`) | `Piece B2` | `252 x 729` | `-15` | `9445.95` | `1.1655` | `—` | `1.039` | `1.2412` | `1.5800e+25` | `1.6274` | `15840.84` | `—` | `—` | `—` | `—` |
| `3` (`11`) | `R = 1` | `240 x 729` | `-576` | `10326.85` | `0.9985` | `0.3010` | `1.020` | `1.0039` | `4.0963e+25` | `1.0109` | `18566.55` | `5.2%` | `46.9%` | `0.62%` | `47.23%` |
| `3` (`11`) | `Strip` | `1458 x 729` | `-318` | `16314.51` | `1.4186` | `1.1722` | `1.023` | `1.8350` | `6.3053e+26` | `3.3526` | `29283.12` | `11.0%` | `24.3%` | `57.29%` | `7.39%` |

Note: `Piece B2` denotes the $P_1 P_2 R$ sub-block ($\ge 2$ prime factors of degree $> m$ and $\deg P^+ \le 2m$). At `m = 1, 2, 3`, `CS_op / 3^{3m}` is computed as $\sqrt{R / 3^{2m}}\,\|M\|_{\mathrm{op}} / 3^{3m}$ (so $\sqrt{2}\,\|M\|_{\mathrm{op}}/3^{3m}$ for `ALL` and `Strip`).

---

## 3. Stage 2 — Exact Full `m = 4` (`n = 14`, `13,122 x 6,561`)

Every single row (`13,122` coprime `(A_1, A_2)` pairs; `Piece A = 6,966` with `R = 1 = 1,680`, `Piece B = 5,925` with `Piece B2 (P_1 P_2 R) = 2,454`, `Smooth = 231`) passed exact `Kl_2(0; G) == \mu(G)` and `Primal == Dual` checks (`0` mismatches). Lanczos residuals were $\le 1.2 \times 10^{-15}$.

### 3.1 Exact `M_glob` Operator Norms, `Tr(G^3)`, and `m = 3 -> 4` `log_3` Slopes

| Matrix | Shape (`R x C`) | Exact Sum | `||M||_op` | `op/MP` | `CS_op/3^{3m}` | `gap12` | `Tr2/MP` | `Tr(G^3)` | `Tr3/MP` | `(Tr3)^{1/6}` | `CS_Tr3/3^{3m}` | `op` slope (`3->4`) | `(Tr3)^{1/6}` slope (`3->4`) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ALL` | `13122 x 6561` | `-501` | `197849.43` | `1.1049` | `0.5265` | `1.0031` | `1.1445` | `3.2765e+34` | `1.3625` | `565676.96` | `1.5053` | `2.4799` | `2.8300` |
| `Piece A` | `6966 x 6561` | `5136` | `176436.02` | `1.1242` | `0.3421` | `1.0199` | `1.1860` | `1.1470e+34` | `1.4524` | `474887.92` | `0.9208` | `2.4782` | `2.7849` |
| `Piece B` | `5925 x 6561` | `-5670` | `160026.31` | `1.1551` | `0.2862` | `1.0062` | `1.2452` | `5.5895e+33` | `1.6199` | `421271.08` | `0.7533` | `2.5285` | `2.9121` |
| `Piece B2` | `2454 x 6561` | `-2253` | `146509.58` | `1.1369` | `0.1684` | `1.0076` | `1.2251` | `2.2726e+33` | `1.5640` | `362595.11` | `0.4168` | `2.4954` | `2.8497` |
| `R = 1` | `1680 x 6561` | `3120` | `155001.99` | `1.0068` | `0.1476` | `1.0082` | `1.0017` | `3.5297e+33` | `1.0041` | `390202.63` | `0.3715` | `2.4656` | `2.7720` |
| `Strip` | `13122 x 6561` | `-501` | `245715.85` | `1.3722` | `0.6539` | `1.0383` | `1.8144` | `7.8153e+34` | `3.2499` | `653869.60` | `1.7400` | `2.4687` | `2.8271` |

### 3.2 Exact `m = 4` 4-Way `Tr(G^3)` Decomposition

| Matrix | `Diag%` | `2-Eq%` | `Conj%` (`3in1% + 3rd%`) | `PureTriple%` | `Pure / 3^{17m}` |
|---|---|---|---|---|---|
| `ALL` | `26.87%` | `57.27%` | `0.073%` (`0.041% + 0.032%`) | `15.79%` | `18.5964` |
| `Piece A` | `14.68%` | `57.09%` | `0.066%` (`0.027% + 0.039%`) | `28.17%` | `11.6164` |
| `Piece B` | `11.27%` | `54.21%` | `0.156%` (`0.056% + 0.100%`) | `34.37%` | `6.9072` |
| `R = 1` | `3.57%` | `41.82%` | `0.067%` (`0.013% + 0.053%`) | `54.55%` | `6.9224` |
| `Strip` | `11.27%` | `24.12%` | `57.912%` (`33.797% + 24.115%`) | `6.71%` | `18.8455` |

Key structural takeaways at `m = 4`:
1. `ALL` `CS_op / 3^{3m}` drops cleanly from `0.9323 (m=3) -> 0.5265 (m=4)`, matching the $3^{-m/2}$ Marchenko-Pastur power saving (`op` slope `2.4799` vs MP `2.5000`).
2. `Tr3/MP` decreases monotonically across `m = 1..4` (`1.8558 -> 1.4581 -> 1.3790 -> 1.3625`), with `(Tr3)^{1/6}` slope `2.8300` tracking $17/6 = 2.8333$, while `R = 1` sits at exact MP (`op/MP = 1.0068`, `Tr2/MP = 1.0017`, `Tr3/MP = 1.0041`).
3. `Conj%` collapses exponentially (`45.53% -> 2.94% -> 0.61% -> 0.073%`) due to $\psi_{A_2}(y A_1^{-1})$, while `Strip` remains locked at `Conj = 57.912%` and `Tr3/MP = 3.2499`.

---

## 4. Stage 3 — `m = 5` (`n = 17`, `243` Monic $A_2$, `118,098` Pairs, `N_y = 59,049`)

### 4.1 Exhaustive `m = 1..5` `W_avg(y_0, A_1)` & `T_avg(S', A_1)` (`3^m x 3^{m+1}` and `deg A_1 = m` `3^m x 2·3^m`)

At `m = 5`, C++ DDF + SWAR prime-sieve propagation computed **100% exhaustive** `W_avg` and `T_avg` across all `243` monic degree-`5` $A_2$ moduli (`118,098` coprime pairs: `Piece A = 60,768` with `R = 1 = 11,070`, `Piece B1 = 33,090`, `Piece B2 = 21,192`, `Smooth = 3,048`; cross-checked on `m = 3, 4` with `0` mismatches and `16` direct `chi_G` `m = 5` checks with `0` mismatches).

| `m` (`n`) | Shape (`3^m x 3^{m+1}`) | `||T_avg||_F^2` | `sum ||T_{A_2}||_F^2` | Cancel Ratio | `||T_avg||_op` | `log_3(Tr2_T)` | `CS_T(k2)` | `CS_T(k2)/3^{3m}` | `CS_T(k2)/3^{2.5m}` | `||W_avg||_F^2` | `||W_avg||_op` | `cross_A2_ratio` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `1` (`5`) | `3 x 9` | `184.0` | `120.0` | `1.5333` | `12.51` | `9.214` | `37.7` | `1.3956` | `2.4173` | `552.0` | `21.67` | `1.6225` |
| `2` (`8`) | `9 x 27` | `32780.0` | `32886.0` | `0.9968` | `82.44` | `17.148` | `577.0` | `0.7914` | `2.3743` | `322452.0` | `266.04` | `1.1728` |
| `3` (`11`) | `27 x 81` | `2120660.0` | `1881306.0` | `1.1272` | `489.22` | `23.922` | `6421.9` | `0.3263` | `1.6953` | `58927338.0` | `2507.57` | `1.7024` |
| `4` (`14`) | `81 x 243` | `134859366.0` | `139251516.0` | `0.9685` | `2289.40` | `30.420` | `66265.3` | `0.1247` | `1.0093` | `11315975886.0` | `21077.86` | `1.4808` |
| `5` (`17`) | `243 x 729` | `11218410942.0` | `11070740514.0` | `1.0133` | `12288.76` | `37.462` | `794084.4` | `0.05534` | **`0.8627`** | `2714569289262.0` | `191520.26` | `1.5700` |

Additional exhaustive `m = 5` (`n = 17`) observables:
- **Exact Global Two-Point Sum** (`3^{17} = 129,140,163` space): $\sum_{A_2} \Sigma_2^{\mathrm{cop}}(A_2; 1) = +34,881$ (`|Sig|/3^{3m} = 0.002431`; `Piece A = +15,108`, `Piece B = +15,783`, `Piece B2 = +11,019`).
- **Delocalization & Effective Rank (`T_avg`, `243 x 729`)**: `sv1/MP = 1.1466`, `R_eff = 168.21`, Vilenkin $\Delta_2 = 0.49703$, `S'=0` Frobenius share $= 0.00439$ (vs uniform $3^{-5} = 0.00412$).
- **Restricted `deg A_1 = 5` (`243 x 486`)**: `||T_avg||_op = 10408.09` (`sv1/MP = 1.1013`, `cancel = 1.0090`, `R_eff = 147.19`), `||W_avg||_op = 160384.33`.
- **`m = 5` Sub-blocks (`243 x 729`)**: `Piece A`: `||T_avg||_op = 9033.68` (`sv1/MP = 1.1354`, `R_eff = 167.38`); `Piece B`: `||T_avg||_op = 7617.13` (`sv1/MP = 1.0866`, `R_eff = 169.77`); `Piece B2 (P_1 P_2 R)`: `||T_avg||_op = 5456.80` (`sv1/MP = 1.1203`, `R_eff = 165.66`).
- **Incremental `log_3` Slopes (`m = 1 -> 2 -> 3 -> 4 -> 5`)**:
  - `||T_avg||_F^2`: `4.7174 -> 3.7954 -> 3.7798 -> 4.0242` (tracks $3^{4m}$)
  - `||W_avg||_F^2`: `5.7984 -> 4.7406 -> 4.7857 -> 4.9883` (tracks $3^{5m}$)
  - `||T_avg||_op`: `1.7161 -> 1.6209 -> 1.4047 -> 1.5296` (tracks $3^{1.5m}$)
  - `||W_avg||_op`: `2.2826 -> 2.0421 -> 1.9378 -> 2.0087` (tracks $3^{2.0m}$)
  - `CS_T(k2)`: `2.4837 -> 2.1934 -> 2.1245 -> 2.2606` (tracks $3^{2.25m}$; strictly crosses below $3^{2.5m}$ at `m = 5` with ratio `0.8627`!).

### 4.2 Stratified `m = 5` `M_glob` Sub-Blocks (`N_y = 59,049`)

Since a dense `59,049 x 59,049` `float64` matrix (`26.0 GiB`) exceeds `12 GiB` CPU RAM, exact row-Gram matrices $K = M_{\mathrm{sub}} M_{\mathrm{sub}}^T$ were computed in `torch.float64` across stratified `A_2` sub-blocks spanning all `15` monic degree-`5` factorization classes:

| Sub-Block (`m = 5`, `N_y = 59,049`) | Shape (`R_sub x 59049`) | `sum` | `||M_sub||_op` | `op/MP` | `gap12` | `Tr2/MP` | `Tr(K^3)` | `Tr3/MP` | `(Tr3)^{1/6}` |
|---|---|---|---|---|---|---|---|---|---|
| `R = 1` (stratified `deg P = 16`) | `20 x 59049` | `216` | `1627578.55` | `1.0009` | `1.0112` | `1.0000` | `3.3187e+38` | `1.0001` | `2631241.46` |
| `Piece A` (`dmax in 11..13`) | `240 x 59049` | `-58` | `1644792.00` | `1.1495` | `1.0044` | `1.1860` | `2.1647e+39` | `1.5045` | `3596667.04` |
| `Piece A` (`dmax in 11..15`) | `380 x 59049` | `-432` | `1669356.84` | `1.1291` | `1.0041` | `1.1495` | `3.5612e+39` | `1.3986` | `3907798.21` |
| `Piece B` (`15` stratified $A_2$) | `2631 x 59049` | `2402` | `1779651.41` | `1.2308` | `1.0016` | `1.3445` | `1.7393e+40` | `2.0091` | `5090108.44` |
| `Piece B2 (P_1 P_2 R)` (`15` strat. $A_2$) | `1079 x 59049` | `208` | `1739904.93` | `1.1697` | `1.0022` | `1.2457` | `9.6955e+39` | `1.6819` | `4617724.29` |
| `Mix_PA_PB` (`380 PA + 380 PB`) | `760 x 59049` | `—` | `1710620.08` | `1.1115` | `1.0035` | `1.1268` | `7.3526e+39` | `1.3350` | `4409673.49` |

`R = 1` converges monotonically to exact Marchenko-Pastur (`Tr3/MP`: `5.9496 -> 0.9353 -> 1.0109 -> 1.0041 -> 1.0001`), and the balanced `760 x 59,049` `Piece A + Piece B` sub-block maintains `op/MP = 1.1115`, `gap12 = 1.0035`, `Tr2/MP = 1.1268`, and `Tr3/MP = 1.3350`.

---

## 5. Honest Verification Ledger

- **Fully Verified Exact (All Pairs / Exhaustive):** Stage 1 (`m = 1, 2, 3`), Stage 2 (`m = 4`, all `13,122 x 6,561` entries), and Stage 3A (`m = 5` `W_avg` & `T_avg` across all `243` monic $A_2$, `118,098` pairs).
- **Stratified Sub-Block Verified:** Stage 3B (`m = 5` `M_glob` at `N_y = 59,049`) covers stratified sub-blocks across all `15` monic degree-`5` $A_2$ classes rather than all `118,098` rows simultaneously.
- **Standalone Script Note:** `exp29_colab_gpu_m4_m5_sweep.py` archives the full self-contained pipeline (C++ OpenMP + PyTorch CUDA/CPU) and passed `py_compile` + `--self-test` verification without interfering with any existing lab scripts.
