# Experiment 49 (`q = 3`): Exact `m = 4` $\Delta_y$-Dual Fourier Completion & `m = 5` `Tr(G^4)` Frontier

- **Author**: `nap`
- **Lab Track**: Odd-Characteristic Compact-Box (`q = 3`, $\mathbb{F}_3[T]$), Frontier Extension of `exp44` & `exp34`
- **Reproducibility Script**: `exp49_colab_gpu_m4_deltay_and_m5_TrG4.py`

---

## 1. Execution Environment, Colab Probe & Fallback Decision

1. **Colab Probe (`colab-mcp`)**:
   - Connected to Google Colab (`open_colab_browser_connection` returned `True`), updated and ran a live runtime probe cell.
   - Observed runtime environment: `nvidia-smi: not found`, `torch 2.14.1+cpu` (`torch.cuda.is_available() == False`), 2-vCPU Xeon, `12 GiB` RAM (CPU-only runtime, no GPU allocated).
2. **Clean Local Fallback (`32`-thread AVX-512 Engine)**:
   - Per fallback discipline, executed locally on `16C/32T` AMD Ryzen 9 8945HX (`15.3 GiB` RAM) using `gcc -O3 -fopenmp -march=native` (AVX-512 + FMA) driven by `python -B -I` (using exact `fractions.Fraction` Step-6 ledger, generalized bitplane kernels for `d = 11..16`, `__int128` + 15-bit/18-bit Ozaki exact Eisenstein GEMMs, SSD-streamed `K_row` for `nr > 12,500`, and `106`-bit Double-Double trace verification).
3. **Verification & Cleanliness Ledger**:
   - **Startup self-tests** (executed at the start of both `--part a` and `--part b`): **`295,854` checks, `0` mismatches** (`Mobius`, `kl_ph`, generalized bitplane `d = 11..15` vs exact `kl_y_vec_fast_c` across all `59,049` entries per degree, mod-`P` FT, `MP_Tr4`).
   - **Part (A) (`--part a`)**: `236.49s` (`3m57s`), **`EXIT=0`**, **`0` mismatches** (`m = 2, 3` vs `exp44`; exact `__int128` completion identity, `C4(0) == Diag_cross`, exact `Z[w_3]` Parseval, and exact `S_cross(dy) == 2 * A_vec[dy]` across all `40`, `364`, and `22` sampled `dy` reps).
   - **Part (B) (`--part b`)**: `1078.93s` (`18m0s`), **`EXIT=0`**, **`0` mismatches** (`m = 1..4` exact checkpoints vs `exp44`; `m = 4` `ALL` 106-bit DD `rel_err = 1.60e-15`; `m = 5` census `Sig_glob = 34,881` vs `exp29`/`exp34`; `m = 5` `R = 1` ALL-ROWS `op = 2,294,472.14` and `DD_err = 6.12e-15`; `m = 5` `Piece B2` ALL-ROWS `op = 2,271,799.82` vs `exp34`).
   - Workspace left clean (`0` stray `.dll`, `.exe`, `.bin`, `.o`, or `.c` files).

---

## 2. Part (A): Exact `m = 4` $\Delta_y$-Dual Fourier Completion (`13,122 x 13,122` Pairs, `N_y = 6,561`)

### 2.1 Exact Integer Totals (`m = 2, 3 -> m = 4`)

| Quantity | `m = 2` (`ny=81, nr=162`) | `m = 3` (`ny=729, nr=1,458`) | `m = 4` (`ny=6,561, nr=13,122`) |
| :--- | ---: | ---: | ---: |
| Runtime (`0` mismatches) | `0.04s` (`40` `dy`s) | `7.65s` (`364` `dy`s) | `208.79s` (`ALL 3,280 dy_reps`) |
| `F_dy_comp` | `2,952,392,565,006` | `1,514,181,903,892,285,248` | `796,662,562,288,607,587,848,348` |
| `Diag_cross` (`dy = 0`) | `2,761,300,947,798` | `1,505,150,659,311,690,762` | `795,936,043,407,472,634,760,138` |
| `Conj_cross` | `-4,805,354,484` | `856,035,393,542,442` | `10,181,278,335,802,809,366` |
| `Exact_S_cross` (`A_hat(0)`) | `195,896,971,692` | `8,175,209,187,052,044` | `716,337,602,799,150,278,844` |
| `max_{xi != 0} |A_hat(xi)|` | `83,546,076,240` | `13,524,373,392,726,834` | `660,519,785,159,079,912,018` |
| `Spec_DeltaY_Max |A_hat|` | `195,896,971,692` | `13,524,373,392,726,834` | `716,337,602,799,150,278,844` |
| `F_dy_comp` `same_xi` | `73,401,135,012` (`2.49%`) | `4,115,070,687,339,972` (`0.27%`) | `216,472,801,134,532,778,820` (`0.03%`) |
| `F_dy_comp` `gcd = 1` | `2,788,291,103,112` (`94.44%`) | `1,425,847,271,074,301,646` (`94.17%`) | `747,946,381,726,802,662,550,154` (`93.88%`) |
| `F_dy_comp` `gcd != 1` | `164,101,461,894` (`5.56%`) | `88,334,632,817,983,602` (`5.83%`) | `48,716,180,561,804,925,298,194` (`6.12%`) |
| `avg(|K|^2) / avg(C4(0))` | `1.0692` | `1.0060` | `1.0009` |
| `max(|K|^2 / C4(0))` (`gcd=1`) | `11.92` (`11.55`) | `20.73` (`20.73`) | `34.52` (`34.52`) |

At `m = 4`, `A_full_hat` ranges tightly over `[795,501,815,322,964,099,936,779, 796,662,562,288,607,587,848,348]`, and the `22`-`dy` degree-stratified `Abs_y1_Only` estimate (exact per-`dy` checked via 15-bit Ozaki + Karatsuba GEMM against `2 * A(dy)`) is `6.9840e+25 +/- 2.394e+24` (`875.56 +/- 30.02 * 3^{48}`).

### 2.2 Step-6 Normalized Ledger (`Val / 3^{12m}`, Margin `3^{12m} / Val`) & `log_3` Scaling Slopes

Target 12-wall denominators: `3^{24}` (`m = 2`), `3^{36}` (`m = 3`), `3^{48}` (`m = 4`).

| Stage / Bound | `m=2` `Val/3^{24}` (`Margin`) | `m=3` `Val/3^{36}` (`Margin`) | `m=4` `Val/3^{48}` (`Margin`) | `2->3` Slope | `3->4` Slope |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `W4_Weil_Pointwise` | `131385847618.84` (`0.0000`) | `26375404387782.11` (`0.0000`) | `7035908544032498.00` (`0.0000`) | `16.8261` | `17.0849` |
| `S127_Abs_all` | `284.700116` (`0.003512`) | `2460.697272` (`0.000406`) | `19193.926065` (`0.000052`) | `13.9632` | `13.8698` |
| `Weil_Mod_GrGrp_Dual_y` | `5867136.00` (`0.0000`) | `180057685.33` (`0.0000`) | `4291791653.93` (`0.0000`) | `15.1166` | `14.8865` |
| `Parseval_dy_L2_Upper` | `791.933378` (`0.001263`) | `7310.420046` (`0.000137`) | `65467.835588` (`0.000015`) | `14.0231` | `13.9955` |
| `Abs_y1_Only (4-Kl)` | `86.737166` (`0.011529`) | `288.388202` (`0.003468`) | `875.555785` (`0.001142`) `[strat]` | `13.0936` | `13.0109` |
| **`DeltaY_Dual_Completed`** | `10.453555` (`0.095661`) | `10.088181` (`0.099126`) | **`9.987440`** (`0.100126`) | **`11.9676`** | **`11.9909`** |
| `Weil_Diag_Cross_Sub` | `72433.777778` (`0.000014`) | `246992.709648` (`0.000004`) | `654136.816633` (`0.000002`) | `13.1166` | `12.8865` |
| `Diag_Cross_Exact (dy=0)` | `9.776955` (`0.102281`) | `10.028011` (`0.099721`) | `9.978332` (`0.100217`) | `12.0231` | `11.9955` |
| **`Per_dy_Psi (sum|A(dy)|)`** | `1.072826` (`0.932117`) | `0.385455` (`2.594338`) | **`0.099834`** (**`10.016658`**) | `11.0683` | **`10.7703`** |
| **`Spec_DeltaY_Max |A_hat|`** | `0.693614` (`1.441725`) | `0.090106` (`11.098084`) | **`0.008980`** (**`111.353142`**) | `10.1423` | **`9.9010`** |
| **`Exact_S_cross (A_hat(0))`** | `0.693614` (`1.441725`) | `0.054467` (`18.359730`) | **`0.008980`** (**`111.353142`**) | `9.6841` | **`10.3593`** |

**Part (A) Takeaways**:
1. **`F_dy_comp` stays strictly `< 12.00`**: the `m = 3 -> 4` `log_3` slope is **`11.9909`** (vs `11.9676` at `m = 2 -> 3`), and `F_dy_comp / 3^{12m}` drops cleanly through `10` (`10.4536 -> 10.0882 -> 9.9874`), driven by `Diag_cross = 9.9783 * 3^{48}`.
2. **Off-diagonal `Per_dy_Psi` beats `12.00` by `> 1.2` powers of `3`**: `m = 3 -> 4` slope **`10.7703`**, shrinking `Per_dy_Psi / 3^{12m}` from `1.0728 -> 0.3855 -> 0.0998` (**`10.02x` margin** below `3^{48}`).
3. **`Spec_DeltaY_Max` and `Exact_S_cross` shatter the `12`-wall**: `0.008980 * 3^{48}` (**`111.35x` margin** below `3^{48}`, up from `18.36x` at `m = 3` and `1.44x` at `m = 2`), with slopes `9.9010` and `10.3593`.

---

## 3. Part (B): `m = 1..4` Verification & `m = 5` `Tr(G^4)` (`N_y = 59,049`)

### 3.1 `m = 1..4` Checkpoints & `m = 5` Exact Census

| `m` | `n` | Shape (`ALL`) | `ALL Tr(G^4)` | `Tr4 / MP` | `CS_Tr4 / 3^{3m}` | Notes |
| ---: | ---: | :---: | ---: | ---: | ---: | :--- |
| `1` | `5` | `18 x 9` | `3.64673e+12` | `2.5445` | `1.9471` | `0.01s`, exact |
| `2` | `8` | `162 x 81` | `1.01101e+24` | `1.8187` | `1.9426` | `0.02s`, exact |
| `3` | `11` | `1,458 x 729` | `2.94176e+34` | `1.6807` | `1.4622` | `0.85s`, exact |
| `4` | `14` | `13,122 x 6,561` | `8.895356e+44` | `1.6429` | `1.1059` | `43.88s`, 106-bit DD `rel_err = 1.60e-15` |
| `4` (`PieceB2`) | `14` | `2,454 x 6,561` | `3.413895e+43` | `2.0077` | `0.3182` | Exact all-rows `Piece B2` |

`m = 5` exact `T_avg(0, A_1)` & DDF census (`14.74s`): `Sig_glob = 34,881` (`0` mismatches vs `exp29`/`exp34`), `ALL = 118,098`, `PieceA = 60,768`, `R = 1 = 11,070`, `PieceB = 54,282`, `PieceB2 = 21,192`, `Smooth = 3,048`.

### 3.2 Exact ALL-ROWS `m = 5` `R = 1` & `Piece B2` vs `m = 4`

| Block (Exact ALL-ROWS) | `m = 4` Shape | `m = 5` Shape | `m = 5 Tr(G^4)` | `Tr4/MP` (`m4 -> m5`) | `CS_Tr4/3^{3m}` (`m4 -> m5`) | `raw r8/3^{3m}` (`m4 -> m5`) | `(1/8)log_3` Slope (`MP`, bulk `2.7500`) |
| :--- | :---: | :---: | ---: | :---: | :---: | :---: | :---: |
| **`R = 1`** | `1,242 x 6,561` | **`11,070 x 59,049`** | **`1.083462e+54`** (`DD 6.12e-15`) | `1.0069 ->` **`1.0005`** | `0.2821 ->` **`0.1714`** | `0.5576 ->` **`0.3959`** | **`2.6882`** (`2.6889`) |
| **`Piece B2`** | `2,454 x 6,561` | **`21,192 x 59,049`** | **`1.013612e+54`** | `2.0077 ->` **`2.0630`** | `0.3182 ->` **`0.2352`** | `0.5202 ->` **`0.3926`** | **`2.7437`** (`2.7406`) |

- `m = 5 R = 1`: `gen = 198.3s`, `K = 32.5s`, `an = 35.5s`, `op = 2,294,472.14`, `max_kl = 13,118`.
- `m = 5 Piece B2` (SSD-streamed `K_row`): `gen = 4.1s`, `K = 124.0s`, `an = 66.9s`, `Tr3/MP = 1.5952`, `op = 2,271,799.82`, `max_kl = 70,225` (validating `int32` storage).

### 3.3 `m = 5` Stratified Sub-Matrices (`3 x 15-A2`, `ALL_30A2`, `ALL_1_6u`) & `m = 4` Finite-`nr` Calibration

Because full `ALL` (`118,098 x 59,049`) exceeds host RAM (`K_row` would require `111.6 GB`), we measured BOTH clustered `A_2`-stratified folds (`3 x 15-A2` across all `15` monic degree-5 factorization classes, plus `ALL_30A2`) and a `1/6` uniform-across-all-`243`-`A_2`s sample (`ALL_1_6u`, `19,683 x 59,049`), and calibrated finite-`nr` row-subsampling bias directly at `m = 4`:

1. **Direct `m = 4` Finite-`nr` Calibration (`Tr4/MP` vs `TRUE`)**:
   - `PieceA` (`TRUE = 1.7940`): `10-A2 = 2.7463 (1.5308x)`, `20-A2 = 2.4118 (1.3443x)`, `unif 1/16 = 2.9025 (1.6179x)`, `unif 1/6 = 2.6701 (1.4883x)`.
   - `PieceB` (`TRUE = 2.1331`): `10-A2 = 3.2117 (1.5057x)`, `20-A2 = 2.8426 (1.3327x)`, `unif 1/16 = 4.0840 (1.9146x)`, `unif 1/6 = 3.4762 (1.6297x)`.
   - `ALL` (`TRUE = 1.6429`): `10-A2 = 2.6696 (1.6249x)`, `20-A2 = 2.2697 (1.3815x)`, `unif 1/16 = 3.2918 (2.0036x)`, `unif 1/6 = 2.6815 (1.6322x)`.
   - *Key finding*: Sub-sampling rows down to fraction `f < 1` inflates `Tr4 / MP` monotonically because 1- and 2-row structured contributions shrink slower than `MP`'s 4-row bulk terms (`nr^4`). Naive `(Tr4/MP)_sub * MP_full` over-estimates full `Tr(G^4)`; matching `nr / ny` (`f`) via `m = 4` calibration removes this finite-`nr` inflation.

2. **Measured `m = 5` Stratified Samples**:

| Sample | Shape | `Tr(G^4)` | `Tr4 / MP` | `Tr3 / MP` | `op / MP` | `CS_Tr4 / 3^{15}` | `raw r8 / 3^{15}` |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `PieceA` (`3x15-A2`) | `~3,117 x 59,049` | — | `2.5472 +/- 0.0106` | `1.7907` | `1.1788` | — | — |
| `PieceB` (`3x15-A2`) | `~2,652 x 59,049` | — | `3.0881 +/- 0.0141` | `2.0062` | `1.2300` | — | — |
| `ALL` (`3x15-A2`) | `5,904 x 59,049` | — | `2.6174 +/- 0.0005` | `1.8335` | `1.1838` | — | — |
| `ALL_30A2` | `11,808 x 59,049` | `3.546459e+53` | `2.3492` | `1.7275` | `1.1604` | `0.1540` | `0.3443` |
| `ALL_1_6u` (`1/6` all `243 A_2`) | `19,683 x 59,049` | `6.041563e+53` | `2.6056` | `1.8492` | `1.1819` | `0.2125` | `0.3680` |

3. **Full-Matrix `m = 5` Projections (`PieceA`, `PieceB`, `ALL`)**:

| Block | Full `nr` | Unadj `Tr4` (`slope`) | Calibrated `Tr4/MP` (divisor) | Calibrated `Tr4` | `CS_Tr4/3^{15}` (`m4 -> m5`) | `raw r8/3^{15}` (`m4 -> m5`) | Cal `(1/8)log_3` (`MP`) |
| :--- | ---: | :---: | :---: | ---: | :---: | :---: | :---: |
| **`PieceA`** (`via 15-A2`) | `60,768` | `1.4884e+55` (`2.8255`) | `1.5744` (`/1.6179`) | `9.2001e+54` | `0.6856 -> 0.5247` | `0.6653 -> 0.5172` | `2.7707` (`2.7856`) |
| **`PieceB`** (`via 15-A2`) | `54,282` | `8.6548e+54` (`2.8666`) | `1.6129` (`/1.9146`) | `4.5203e+54` | `0.5647 -> 0.4537` | `0.5943 -> 0.4732` | `2.7927` (`2.8245`) |
| **`ALL`** (`via ALL_1_6u`) | `118,098` | `4.4035e+55` (`2.8019`) | **`1.5964`** (`/1.6322`) | **`2.6979e+55`** | `1.1059 ->` **`0.8367`** | `0.7820 ->` **`0.5916`** | **`2.7461`** (`2.7494`) |

*(Note: `PieceA` and `PieceB` have slightly super- or sub-quadratic row-count ratios `60768/6966 = 8.72x` and `54282/5925 = 9.16x` from `m = 4` to `m = 5`, shifting their MP slopes away from `2.7500`; `ALL` preserves `nr = 2 * 3^{2m}` (`9.000x`), giving MP slope `2.7494 < 2.7500`.)*

---

## 4. Honest Verdict

1. **Part (A) (`m = 4` $\Delta_y$-Dual) — Strong Positive**: Exact `__int128` completion to `13,122 x 13,122` pairs (`N_y = 6,561`) confirms `F_dy_comp / 3^{12m}` descends monotonically through `10` (`10.4536 -> 10.0882 -> 9.9874`) with `m = 3 -> 4` slope **`11.9909 < 12.00`**. The off-diagonal `Per_dy_Psi` drops below `0.10 * 3^{48}` (`10.02x` margin, slope **`10.7703`**), and both `Spec_DeltaY_Max` and `Exact_S_cross` achieve a **`111.35x` margin** below `3^{48}` (`0.008980 * 3^{48}`).
2. **Part (B) (`m = 5` `Tr(G^4)`) — Exact Sub-Block Confirmation + Calibrated Full-Box Scaling**:
   - **Exact All-Rows**: `R = 1` (`11,070 x 59,049`) converges to Marchenko-Pastur (`Tr4/MP = 1.0005`, slope `2.6882 < 2.7500`, `CS_Tr4/3^{15} = 0.1714`); `Piece B2` (`21,192 x 59,049`) gives exact `Tr4/MP = 2.0630` and slope `2.7437 < 2.7500` (`CS_Tr4/3^{15} = 0.2352`).
   - **Full `ALL` (`118,098 x 59,049`)**: Because subsampling `f < 1` inflates `Tr4/MP` (proved directly at `m = 4`), raw `ALL_1_6u` (`2.6056`) scales down via `m = 4` `1/6`-calibration to **`Tr4/MP = 1.5964`** (continuing `2.5445 -> 1.8187 -> 1.6807 -> 1.6429 -> ~1.5964`), yielding projected `CS_Tr4_M / 3^{15} = 0.8367` (`< 1.1059` at `m = 4`) and `(1/8) log_3` slope **`2.7461 < 2.7500`**. Even without `m = 4` finite-`nr` debiasing, the unadjusted `ALL_1_6u` projection gives `CS_Tr4_M / 3^{15} = 0.890 < 1.1059` (`m = 4`).
