# Odd-Characteristic Compact-Box & Lower-Bound Push Blueprint

**Author**: `nap`  
**Interface Target**: `429349613/fq-char2-superpoly-chowla` `v1.0.0` (`Theorem 1.3` / `Proposition 9.1` Gevrey-$G^2$ smooth-collar reduction) paired with `fq-goldbach-twins-lean-full` (bihomogeneous Segre $\mathcal{O}(1,1)$ Betti engine + Hyperplane-Arrangement Excision).

---

## 1. Exact Smooth-Collar Interface (`Theorem 1.3` & `Proposition 9.1`)

1. **Characteristic-independence**: Sections 2, 3, 4, and Subsection 9.1 of `v1.0.0` hold unconditionally for **every fixed prime power $q = p^a \ge 2$ (odd or even)**, using only Weil's Riemann Hypothesis for curves (and Hayes depth-$1$ Weyl/Rhin bounds on $\mathcal{I}_1^-(H)$) plus 1D Kloosterman sums.
2. **Reduced target**: For fixed $\delta \in (0, 5\cdot 10^{-5})$, $w_{\mathrm{lo}}^{\mathrm{sm}} \in C_c^\infty([0, \frac{1}{2}-\delta])$ gives
   $$\Gamma_{\mathrm{lo}}^{\mathrm{sm}}(F) := \sum_{E \mid F} w_{\mathrm{lo}}^{\mathrm{sm}}\!\left(\frac{\deg E}{n}\right)\mu(F/E), \qquad K_h(w_{\mathrm{lo}}^{\mathrm{sm}}) := \mathbb{E}_{F \in \mathcal{M}_n}\!\bigl[J_h(F)\,\Gamma_{\mathrm{lo}}^{\mathrm{sm}}(F)\,\Gamma_{\mathrm{lo}}^{\mathrm{sm}}(F+h)\bigr],$$
   and `Proposition 9.1` defines $K_H^{\mathrm{GB}}(w_{\mathrm{lo}}^{\mathrm{sm}})$ over $\mathcal{M}_{n-1}$ paired with $\mathcal{I}_1^-(H) = \{G \in \mathcal{M}_n : \operatorname{tr}(G) = \operatorname{tr}(H) - 1\}$.
3. **Exact Char-2 vs. Odd-$q$ Gap in `[0, (1/2 - delta)n]^2`**:
   - Section 7 (`prop:thin-seam` on $0.1n \le d, e \le (\frac{1}{2}-\delta)n$, $|d-e| \le 6u^4$) is **already characteristic-independent conditionally on `prop:long-axis`** ($B = 5, \kappa = 2$).
   - **Only two Char-2 modules need odd-$q$ replacements**:
     1. `prop:long-axis` ($|d - e| > 6u^4$, $d \le (\frac{1}{2}-\delta)n$, short mask $\le z_*$ to $O(n^{-5})$);
     2. `prop:low-diagonal` ($0 \le d, e \le 0.11n$ to $O(n^{-5})$).
   - Char-2 Frobenius kernels ($X_0 \mapsto X_0 + \pi x^2$, fibre dim $\approx n_0/2$) fail in odd $p \ge 3$ ($n_0/p \le n_0/3$, plus Sawin–Shusterman `T^p` Betti $\binom{2n}{n/p} \implies q > 4p^2e^2$ excludes all prime fields $q = p$ and $q = p^2$).

---

## 2. Empirical Compact-Box Anatomy over $\mathbb{F}_3, \mathbb{F}_5, \mathbb{F}_7, \mathbb{F}_9$ (`Exp 1`)

- Exhaustive Pellet–Stickelberger check `mu(f) = (-1)^d * chi_q(Disc_T(f))`: **`11,056`** monic polynomials (`deg 2..4` over $\mathbb{F}_3, \mathbb{F}_5, \mathbb{F}_7, \mathbb{F}_9$), **`0` mismatches**.
- **Gevrey smoothness kills the upper corner `d_1 + d_2 > n/2`**: At $\mathbb{F}_3, n = 9, h = T^8+1$ (`delta = 0.05`), `hard_0.45` has `upper L1 * n^2 / S_q = 8.6216` (`n^2|K|/S_q = 5.56200`), whereas `gevrey_bump` crushes `upper L1` by $325\times$ to `0.02655` (`n^2|K|/S_q = 0.02021`) and `gevrey_exp` gives `upper L1 = 0.00012` (`n^2|K|/S_q = 0.20689`).
- **Low-diagonal dominance & checkerboard cancellation**: Dominant mass sits in $d_1 + d_2 \le n/2$ with $\max(d_1, d_2) \in \{0, 1, 2\}$ (e.g. $\mathbb{F}_3, n = 8, h = 1$: `low L1 = 41.86 -> n^2|K|/S_q = 0.23600`). High-degree shifts ($h = T^{n-1}+1$) decorrelate $F'$ from $(F+h)'$ cleanly compared to constant $h = 1$.
- **Frobenius $p$-cosets**: On `low-diagonal` where degree headroom exists, $|V| = 25..27$ cosets $F_0 + w(T^p)$ achieve **`72.9%–82.4%`** cancellation (`|sum|/L1 ~ |V|^{-1/2}`).

---

## 3. Quantitative Lower-Bound Push: Exact Corner Ceiling vs. Actionable Candidates

1. **Direct Plug-in Bottleneck on `[0, (1/2 - delta)n]^2`**:
   Because our bihomogeneous Segre $\mathcal{O}(1,1)$ engine scales with $L = (1 - x_1 - x_2)n$, the top-right corner $(x_1, x_2) = (\frac{1}{2}-\delta, \frac{1}{2}-\delta)$ has $L_{\min} = 2\delta n$, yielding
   $$q_0^{\mathrm{HE}}(\delta) = \min_{u_0 \in (0,1)}\left[u_0^{-1}(1+2u_0)^{4+\frac{2}{\delta}}(1+u_0)^{\frac{1}{2\delta}}\right]^4 \sim \left(\frac{9e}{2\delta}\right)^4,$$
   which gives $4.84 \times 10^9$ at $\delta = 0.05$ (`2.38e12` at $\delta = 0.01$), beating `27,435,716` only if $\delta > 0.2297$ (floor `3,596,764` as $\delta \to 0.5^-$). Thus replacing the $\delta \downarrow 0$ corner requires breaking the $\kappa(L)$ or Bézout bottleneck directly.

2. **Three Verified Attack Routes (`Exp 2`)**:
   - **Candidate 2A (Immediate, Zero New External Inputs — Upper-Triangular Sylvester Elimination for Short-Interval Chowla)**: Eliminating the top $n_i - L' - c_0$ w-independent rows of $A_i f_i(w) + B_i f_i'(w) = 1$ cuts $\rho = 2s/\eta$ to $\rho_{\mathrm{eff}} = s(1 + 1/\eta)$, dropping Short-Interval $s$-Point Chowla ($\eta = \frac{1}{2}$):
     - $s = 1$: $2{,}755{,}843 \to \mathbf{794{,}969}$ (**`3.47x` drop**; $\eta = \frac{1}{4}$: $50{,}387{,}561 \to \mathbf{7{,}102{,}147}$, **`7.09x` drop**);
     - $s = 2$: $50{,}387{,}561 \to \mathbf{15{,}259{,}548}$ (**`3.30x` drop**).
   - **Candidate 1 (Pushing $\kappa(L)$ Past $\lfloor L/2 \rfloor - 1$ on Non-Wild Fibers)**: Supported by `WAVE75B` (`b_0^{true} \in \{0..6\}` vs $\Lambda(\rho)^L \in [891, 3906]$, true Frobenius weight $q^{L/2}$ after excluding wild $\{a_i \in \mathbb{F}_q[T^p]\}$ fibers):
     - At $\kappa \sim \frac{2}{3}L$ (weight $q^{2L/3}$, exp $3$): Uniform GB **`522,816`** (`52.5x`), Uniform PP **`212,894`** (`37.3x`), Small-Rad Twins **`172,275`** (`35.1x`).
     - At $\kappa = L$ (weight $q^{L/2}$, exp $2$): Uniform GB **`11,324`** (`2,423x`), Uniform PP **`7,260`** (`1,093x`), Small-Rad Twins **`6,368`** (`949x`).
   - **Candidate 3 (`Q_\mu`-Reduced Range 1 / Asymmetric Smooth-Collar)**: Replacing `Q_1(\theta)` with `Q_\mu(\theta)` near $\theta \to 1^-$ at fixed $\kappa = \lfloor L/2 \rfloor - 1$ yields Uniform PP **`3,669,429`**, Small-Rad Twins **`2,823,249`**, Uniform GB **`12,655,766`**.

---

## 4. Zero-Axiom Lean Verification & `2j > L` Obstruction Theorem (`OddQSylvesterCert.lean`, `Exp 3`)

- **Standalone Zero-Axiom Lean 4.36.0 Certificate (`OddQSylvesterCert.lean`, `EXIT=0`, `0` sorry, `0` warnings, `does not depend on any axioms` `[]` across all 6 theorems)**:
  - `sylvester_elim_codim_drop`: `(2 * n - 2) - (n - L' - c0 + 1) = n + L' + c0 - 3` (pure kernel `Nat`, zero imports).
  - Exact cleared-denominator thresholds: `short_chowla_s1_eta_half_improved` (`794,969`), `short_chowla_s2_eta_half_improved` (`15,259,548`), `short_chowla_s1_eta_quarter_improved` (`7,102,147`), `short_chowla_cand1a_kappa_2_3` (`67,639`), `short_chowla_cand1b_kappa_full` (`1,661`).
- **Exact `2j > L` $v$-Deformation Gysin Obstruction (`exp3_kappa_wall_incidence_probe.py`, `EXIT=0`, `243.55s`)**:
  - Across all `216` `(p, L, s, j, stratum)` rows tested, $\dim \widetilde{I}_j = L + r - j$ holds unconditionally up to $j = L$.
  - However, `prop:vanishing`'s zero-section Gysin isomorphism $H_c^{*-2r}(I_j^0, \mathbb{F}_2)(-r) \to H_c^*(I_j, \mathbb{F}_2)$ breaks sharply at $j = \lfloor L/2 \rfloor + 1$ ($2j > L$) even on generic `{a_i notin F_q[T^p]}` fibers (via $I_j^0 = \varnothing$ collapse while $I_j$ is top-dimensional, `Ratio != 1` Betti/Euler mismatch, and mod-$2$ square pullbacks).
  - Moreover, short-interval `a_1 = 1` ($T^n + w$ over $\mathbb{F}_3, L=3, n \in \{5,6,7,8\}$, non-wild!) witnesses exact Frobenius eigenvalue $-q^2 = -q^{2L/3}$ (`S_1..S_3 = \pm[6, -72, 702]`), refuting pure $q^{L/2}$ for $a_1 \in \mathbb{F}_q[T^p]$, while generic `{a_i notin F_q[T^p]}` tracks $q^{L/2}$.

---

## 5. Prime-by-Prime Thresholds Under $\dim \Phi^{-1}(v) \le \lfloor L/p \rfloor + 2$ (`Exp 4`)

Using `@429349613`'s critical-value fiber bound $\dim \Phi^{-1}(v) \le \lfloor L/p \rfloor + 2$ (bypassing `2j > L` $v$-deformation with exponent $\mathrm{exp}(p) = \frac{2p}{p-1}$, verified in `exp4_critical_value_p_thresholds.py`, `EXIT=0`, `191.09s`):
- **Standard HE (`(1+2u)^{2 b_bez}`, Regime A)**:
  - $p = 3$: GB `520,174` (`a0=12`), PP `211,695` (`a0=12`), TP `171,753` (`a0=11`); $p = 5$: `74,617` / `37,190` / `31,348`.
  - **Prime fields ($q = p$, `a0 = 1`)**: $p_0 = \mathbf{11{,}317}$ (GB), $\mathbf{7{,}237}$ (PP), $\mathbf{6{,}361}$ (TP).
- **Halved Bézout (`(1+2u)^{b_bez}`, Regime B)**: $p = 3 \implies 103{,}210$ / $41{,}793$ / $28{,}093$; prime fields $p_0 = \mathbf{4{,}583}$ / $\mathbf{3{,}229}$ / $\mathbf{2{,}609}$.
- **Full Bézout-Free (`(1+u)^{b_bez}`, Regime C)**: $p = 3 \implies 29{,}596$ / $12{,}633$ / $6{,}801$; prime fields $p_0 = \mathbf{2{,}357}$ / $\mathbf{1{,}877}$ / $\mathbf{1{,}399}$.
- **Smooth-Collar Corner ($\delta = 0.05$)**: $p=3$ drops `263x` (`4.84e9 -> 18,359,770`); prime fields at $p_0 = 69{,}623$ (A) / $7{,}349$ (C).
- **Finite-Field Fiber Audit (`81 + 6` configs over $\mathbb{F}_3, \mathbb{F}_5, \mathbb{F}_7$)**: `0` non-wild (`p nmid n`) violations of $q^{\lfloor L/p \rfloor + 2}$, while `6` wild (`p | n`) configs exceed it (`60 > 25` at $p=5,n=5$; `126 > 49` at $p=7,n=7$).

---

## 6. Fourier–Secant Duality, Exact Hankel-Kernel Identity, & Minor-Arc Dominance (`Exp 6`)

Exhaustive radix-$p$ cyclotomic FFT and catalecticant verification in `exp6_f3_fourier_secant_duality.py` (`EXIT=0`, `8.17s`, `0` mismatches) over $\mathbb{F}_3[T]$ ($n = 2..9$) and $\mathbb{F}_5[T]$ ($n = 2..6$):
- **Naive DFT, Parseval, & Catalecticant Audit**: Maximum radix-$p$ FFT discrepancy against naive DFT $\le 7.32 \times 10^{-15}$; exact Parseval verified at every degree; exact catalecticant equivalence `H_mid vs H_{r,n-1-r}` (`0` mismatches).
- **Exact Rank-1 Law**: $\widehat{\mu}(c(1,t,\dots,t^{n-1})) = q\omega_p^{-\operatorname{Tr}(ct^n)}$ (`|\widehat{\mu}| = q`), while $\widehat{\mu}(0,\dots,0,c) = 0$ identically (`0` mismatches across $\mathbb{F}_3, n = 2..4$).
- **Exact Hankel-Kernel Identity**: For $\Gamma_d(F) := \sum_{E \mid F, \deg E = d} \mu(F/E)$,
  $$\widehat{\Gamma}_d(\gamma) = q^d \sum_{\substack{Q \in \mathcal{M}_{n-d} \\ H_{d-1,n-d}(\gamma)\mathbf{q} = 0}} \mu(Q)\,\omega_p^{\operatorname{Tr}\langle\gamma, T^d Q_{\mathrm{low}}\rangle},$$
  verified numerically (`0` mismatches, FFT linearity err $\le 1.21 \times 10^{-13}$ at $n = 9$).
- **Exact Depth-$k$ $\infty$-Annihilation**: Any $\gamma$ supported on the top $k$ coordinates satisfies $\widehat{\Gamma}_d(\gamma) = 0$ for all $d \ge k$; in particular at `(0,...,0,1,0)` ($r = 2$, $n \in \{7,8,9\}$), `d=0` and `d=1` cancel identically with `d>=2` zeros to force $\widehat{\Gamma}_{\mathrm{lo}}^{\mathrm{sm}}(0,\dots,0,1,0) = 0$.
- **Minor-Arc Dominance & Divisor-Averaging Suppression** ($\mathbb{F}_3, n = 9$, $q^{n/2} = 140.2961$):
  - Global $\widehat{\mu}$ peak `450.9889` (`3.2146 q^{n/2}`) sits at rank `r = 4` (`(0,0,0,0,0,2,0,1,0)`), whereas Gevrey divisor-averaging $\widehat{\Gamma}_{\mathrm{lo}}^{\mathrm{sm}}$ suppresses that peak to `1.4627 q^{n/2}`.
  - Global $\widehat{\Gamma}_{\mathrm{lo}}^{\mathrm{sm}}$ peak is `1.9897 q^{n/2}` at `r = 3` (`(1,1,0,1,0,1,0,1,0)`), with `L2(r <= 2) = 0.0013` (`99.87%` of spectral energy on minor arcs $r \ge 3$) and `K_h` spectral-correlation share `share(r <= 2) <= 0.00202`.

---

## 7. Birational / Operator Symmetries, Gowers $U^3$, & Bruhat–Tits Tree Parity Audit (`Exp 7`)

Exhaustive verification in `exp7_f3_birational_and_tree_parity.py` (`EXIT=0`, `110.18s`, `0` mismatches across `363` $\mathbb{F}_3$ monics `deg <= 5`, `780` $\mathbb{F}_5$ monics `deg <= 4`, and `9,720` Bruhat–Tits Euclidean continued-fraction cocycles in $\mathcal{M}_5..\mathcal{M}_8(\mathbb{F}_3)$):
- **Exact Symmetries & Operator Laws (`0` mismatches)**:
  - **Artin–Schreier Pullback**: $\mu(F(T^p - T)) = \mu(F(T))$ unconditionally ($\mathbb{F}_3$ `deg 1..4`: `3/3, 6/6, 18/18, 54/54` with `0` flips; $\mathbb{F}_5$ `deg 1..2`: `5/5, 20/20`), whereas $F(T^3+T)$ flips by $(-1)^{\deg F}$.
  - **`GL_2 / PGL_2` Möbius Cocycle**: Across `11,520` $\mathbb{F}_3$ (`deg 2..5`) and `57,600` $\mathbb{F}_5$ (`deg 2..3`) transforms, $\mu(g \cdot F)/\mu(F) = -1$ iff $c \ne 0$ and $F(a/c) = 0$, completely independent of $\det(g)$.
  - **Kummer Pullback**: $\mu(F(T^2)) = \mu(F)^2 \mathbf{1}_{F(0) \ne 0} \chi_q((-1)^{\deg F} F(0))$ (forgets $\mu(F)$).
  - **Frobenius / TraceGram vs Multiplication Operators**: $\det(\Phi_3) = \chi_3(\operatorname{Disc}(f)) = (-1)^d \mu(f)$ and $\chi_3(\det(\operatorname{TraceGram})) = \chi_3(\operatorname{Disc}(f))$ hold for all `2,184/2,184` squarefrees ($\mathbb{F}_3$, `deg 2..7`, `0` collisions); $\mu(f) \equiv (-1)^n \operatorname{Disc}_T(f) \pmod 3$ holds on all $3^n$ monics (`n = 2..5`) with reduced $\mathbb{F}_3$-degree saturating `2n - 2`.
- **Verified Parity No-Gos**:
  - Char-2-analog multiplication operators $M_g$ (`T D^{(3)}f/f'`, `D^{(3)}f/f'`, `T f''/f'`, `f''/f'`, `T^2 f''/f'`) fail: `26.6%–41.7%` hit `det = 0` (`582..910 / 2184`) and `10..57` full-`charpoly` collisions have opposite $\mu$.
  - **Gowers $U^2, U^3$ & Quadratic Phases over $\mathbb{F}_3^n$ (`n = 4..7`)**: Parity-blind (`Adv_even` achieves smaller normalized `U^2, U^3` norms than `I_n` at `n = 6, 7`; exhaustive `3^{14} = 4,782,969` `deg <= 2` scan at `n=4` gives `max|E[(I_4/E - Adv_even/E) w^Q]| = 1.2990`, while `||mu||_{U^3}` tracks `((16/27)/3^n)^{1/8}` shot noise `0.5583 -> 0.4753 -> 0.4129 -> 0.3590`).
  - **Bruhat–Tits Continued-Fraction Tree**: Locks parity `+/- 1.0000` only on $O(3^{2-n})$ 1-step leaves (`R_1 = const`), while bulk pairs scramble at the Euclidean leaf remainder `c_last`.

---

## 8. Odd-$q$ Trace-Form Gauss-Sum & Newton-Identity Duality Audit (`Exp 11`)

Exhaustive trace-Gram Gauss-sum verification in `exp11_trace_gauss_newton_duality.py` (`EXIT=0`, `43.42s`, `0` mismatches across `21,324` $\mathbb{F}_3$ and `5,860` $\mathbb{F}_5$ coprime pairs and `1,374 + 859` prime powers):
- **Exact Representation & Prime-Power Spectrum**: Define $G_n(f) := (-\varepsilon_q)^{-n} q^{-n/2}\sum_{\deg A < n}\omega_p^{\operatorname{Tr}(\operatorname{Tr}_f(A^2))}$. Then $G_n(f) = \mu(f)$ on all squarefree polynomials ($\mathbb{F}_3$ `n=1..8`, $\mathbb{F}_5$ `n=1..5`, `0` mismatches), is strictly multiplicative on coprime pairs, and obeys exact prime-power formulas ($G(P)=-1$, $|G(P^e)|=q^{(e-1)d/2}$ for $p \nmid e$, $|G(P^e)|=q^{ed/2}$ for $p \mid e$).
- **Squarefull Deconvolution & Moment Growth**: In $\mu = h * G$, $h$ is supported on all **squarefull** polynomials ($h(P^3) \ne 0$, not purely squares $D^2$); $L^1(G_n)$ stays $O_q(1)$ (`1.2440 -> 2.2557` over $\mathbb{F}_3, n=2..8$), while $L^2(G_n)$ diverges as $\Omega(q^{\lfloor n/p \rfloor / 2})$ (`1.2910 -> 4.7290`).
- **Dual Exchange Obstruction (`32` `(p,n,h)` runs, `0` $\mathbb{Z}[\omega_p]$ mismatches)**: In $\mathbb{E}_f[G_n(f)G_n(f+h)] = q^{-2n}(-\varepsilon_q)^{-2n}\sum_{A,B} W_h(A,B)$, Newton linear annihilation ($p \nmid k$) wipes out **`100.00%`** ($\mathbb{F}_3$, `720/720` at $n=6$) and **`93.33%`** ($\mathbb{F}_5$, `560/600` at $n=4$) of $1 \le \max(\deg A,\deg B) < n/2$. However, because $\dim(A,B) = 2n > \dim(f) = n$, Parseval forces $\mathrm{RMS}_{A,B}|W_h| \ge q^{n/2}$ once $\max(\deg A,\deg B) \ge n/2$, leaving `HIGH_TAIL` with **`97.42%–99.95%`** of $L^1$ mass (`23.29–25.91` at $\mathbb{F}_3, n=6$; `16.09–22.90` at $\mathbb{F}_5, n=4$) and $p$-th-power coherent spikes (`9.074` at $\mathbb{F}_3, n=6, h=1$). Raw $(A,B)$ dualization without Poisson/Weil compression of $\deg \ge n/2$ is blocked.

---

## 9. Char-3 Cube-Coset Legendre Collapse, `Wave 124-C` Hybrid Coverage, & Rough-Modulus Obstruction (`Exp 10`)

Verification in `exp10_char3_cube_coset_low_diag.py` (`EXIT=0`, `88.98s`, `0` mismatches):
- **Exact Möbius/Square-GCD Divisor Bridge (`0` mismatches)**: Verified across `28,560` single-slot + `171,360` 4-way bilinear pair checks + `180` ramified-quotient Wronskian checks over $\mathbb{F}_3, \mathbb{F}_9, \mathbb{F}_5$ (`ramified` carries `15.95%–51.15%` of $L^1$ at $d_1=d_2=1$).
- **Derivative-Preserving $p$-Cube Coset Collapse (`0` mismatches)**: Under $F \mapsto F + L^p u(T^p)$ ($L = \operatorname{rad}(\operatorname{lcm}(E_1, E_2))$), $\mu(F)\mu(F+h)$ collapses identically to $(\varepsilon_1\varepsilon_2)\chi_{M_1}(u+c_1)\chi_{M_2}(u+c_2)$ across `3,385` cosets and `76,377` independent DDF points ($\mathbb{F}_3$ `n=4..10`, $\mathbb{F}_9$ `n=3..5`, $\mathbb{F}_5$ `n=5..7`).
- **`Wave 124-C` Coverage Map on `prop:low-diagonal` ($0 \le d_1, d_2 \le 0.11n$)**: Pure Burgess ($\alpha > 1/4$) gives `0%` generic coverage ($h' \ne 0$); `Wave 124-C` hybrid $k$-step $q$-vdC $\times$ Burgess covers smooth moduli ($k_{\min} = 3..14$ for $p=3$; $p=5$ dies once $x_1+x_2 \ge 0.20$).
- **Honest Red-Team Rough-Modulus Obstruction**: Exhaustive $\mathbb{F}_3$ (`n=6..10`), $\mathbb{F}_9$ (`n=4..5`), and Monte Carlo (`n=15..48`) prove `No<m_u` decays only as $n^{-2}$ (vs $n^{-5}$ target), while the unbreakable rough core $\deg(M_{\ge m_u}) \ge 4m_u$ stays a **`Theta(1)` constant fraction (`46.55%–51.30%` at `deg L = 0`; `91.80%–98.60%` at `deg L = floor(0.11n)`)** since $\mathbb{E}[\deg M_{\ge n/3}] \sim \frac{4}{3}n = 4m_u$. Small-divisor DP hits this $\ge 4m_u$ prime wall, and `(E_1, E_2)` averaging strips `0%` (`0/56, 0/46, 0/99`) of rough fibers because $\deg P \le 0.11n < m_u$. Closing the rough tail requires a non-$q$-vdC bilinear dispersion / Kloosterman / monodromy mechanism.

---

## 10. Bézout-Free Diagnosis & Squareful-Part Incidence Desingularization `(1,2,0)+(0,1,1)` (`Exp 5`)

Verification in `exp5_bezout_free_newton_probe.py` (`EXIT=0`, `226.46s`, clean hygiene):
- **Exact `main.tex` §3 Diagnosis**: Asymmetric Segre weights $v_0^* = 1/(1+2u_0)$ are already active and globally optimal ($F(u_0, v_0^*) = (1+2u_0)^2$; symmetric $u_0=v_0$ inflates $\rho=4$ base from `40.7440` to `195.31`). Exact $|\chi_c(V_{\mathrm{gen}}^\circ(a,\rho a))|^{1/a}$ proves `prop:bihom` is tight on generic $\mathcal{O}(1,1)$ complete intersections.
- **Ruled-Out Variants**: Multi-projective splitting saves only $\Theta(a^{-1/2})$; Quadratic Bézoutiant (`b' = b/2`, bidegree `(2,1)`, verified `858` polys `0` failures) worsens the base (`40.9366 > 40.7440` at $\rho=4$); Direct Discriminant Newton Polytopes (`L! Vol`) grow as $((\rho-1)L)^L$, overtaking $\Lambda^L$ around $L \approx 13$; Partial Sylvester helps Short-Interval Chowla (`2,755,843 -> 794,969`) but saves `0..1` variables on GB/PP/TP Grids 1 & 2.
- **Major Threshold Breakthrough — Squareful-Part Incidence Desingularization `(1,2,0) + (0,1,1)`**: Applying Das–Howe zero-cycle truncation on $I_j = \{(w, h_1,\dots,h_s) : f_i(w) = q_i h_i^2,\, \sum \deg h_i = j,\, h_i \text{ sqf}\}$ with Bézout squarefreeness enforced ONLY on the small factors $h_i$ beats both RegA and RegB across all tested $\rho$ (`rho=4`: `40.7440` RegA $\to$ `18.9630` RegB $\to$ **`15.0086` (`s=1`) / `14.9974` (`s=2`)**):
  - `exp = 4` (zero critical-value input): GB `27,380,116 -> 709,847` (`38.6x` drop), PP `228,113`, TP `125,650`, Short-Interval Chowla `50,742` (`s=1`) / `422,493` (`s=2`).
  - `exp(p) = 2p/(p-1)`: $p=3$ GB drops `520,174 -> 38,650` (`PP: 17,944`, `TP: 11,310`); minimal prime fields $p_0$: GB **`11,317 -> 2,579`**, PP **`2,027`**, TP **`1,543`**, Short-Interval Chowla (`eta=1/2`) `s=1: 1,669 -> 233`, `s=2: 7,109 -> 659`.
- **Three Open Mathematical Obligations**: (i) $\mathbb{F}_2$-coefficient Betti ($R\Psi$ or integral $\mathbb{Z}_2$ Das–Howe), (ii) nef `(1,2,0)+(0,1,1)` upper-Betti control via generic smoothness / semi-smallness on $I_j$, (iii) Case I `s=2` shared double roots along non-squarefree $D$.

---

## 11. Exact Hankel–CF Diophantine Lattice, Kurtosis/Coset Gaps, & CF Phase-Degeneracy Obstruction (`Exp 9`)

Verification in `exp9_hankel_cf_lattice_and_moments.py` (`EXIT=0`, `83.42s`, `0` mismatches):
- **Exact Hankel-Kernel = Diophantine CF Lattice Theorem (`0` mismatches)**: Exhaustively verified across `221,427` $\mathbb{F}_3$ ($n=3..9$) and `92,750` $\mathbb{F}_5$ ($n=3..6$) $(\gamma, d)$ pairs plus `195,183 + 77,125` exact $\mathbb{Z}[\omega_p]$ FFT checks that $V_d(\gamma) = \{Q \in \mathcal{M}_{n-d} : \|\alpha_\gamma Q\|_\infty < q^{-d}\}$ is bijectively parameterized with zero degree cancellation by $Q = A Q_k + B Q_{k+1}$ from continued-fraction convergents of $\alpha_\gamma = \sum_{j=0}^{n-1}\gamma_j T^{-j-1}$.
- **Spectral Moments, Coset Kurtosis Gaps, & Divisor-Flag Suppression**: Overall kurtosis $\kappa_4 \approx 2.07\text{--}2.09$ ($\mathbb{F}_3, n=6..9$), generic minor arcs ($r=R_{\max}, m_{\mathrm{eff}}\le 2$) sit cleanly at $\kappa_4 \approx 1.97\text{--}2.01$; `3/3` prefix cosets ($\mathbb{F}_3, n=9$), `5/5` ($\mathbb{F}_5, n=6$), and `25/25` Frobenius dual cosets ($\mathbb{F}_5, n=6$) satisfy $\kappa_4 \ge 2$. Gevrey divisor-flag averaging suppresses $\max_d |\widehat{\Gamma_d}|/q^{n/2}$ from `3.5119` to `1.9897` at $\mathbb{F}_3, n=9$ (`43.3%` peak drop, `71.4%` mean pointwise cancellation) and `3.2673 -> 1.9099` at $\mathbb{F}_5, n=6$ (`41.5%` peak drop, `56.9%` mean pointwise cancellation).
- **CF Phase-Degeneracy Theorem & 1D Fixed-$B$ Obstruction (`1,253,088` $\mathbb{F}_3$ + `452,600` $\mathbb{F}_5$ pencils, `0/134,712` exceptions)**: Because $\|\alpha_\gamma Q_k\|_\infty = q^{-\deg Q_{k+1}}$, the Fourier phase $\varphi_A(A)$ vanishes identically on all $L_A - 1$ lower coefficients of $A$, collapsing each 1D fixed-$B$ pencil to $q$ unweighted $(L_A - 1)$-dim linear Möbius sums inheriting $\lfloor (L_A - 1)/p \rfloor + 2$. Worst-case fixed-$B$ witnesses exceed both $\sqrt{N_A}$ and $q^{(1/2-1/p)d}$ ($\mathbb{F}_3, n=9, d=1, L_A=5 \implies 2.4853\sqrt{N_A} = 2.0695 \cdot 3^{1/6}$; CF minor $m_{\mathrm{eff}}=2 \implies 2.2690\sqrt{N_A}$), while multi-$B$ RMS drops to `0.76–1.34`, proving that joint 2D `(A, B)` dispersion or $d$-flag averaging is required.

---

## 12. Universal Odd-$q$ Even/Odd 50%-Fiber Identity & Char-3 Cartier–Manin Audit (`Exp 12`)

Exhaustive verification in `exp12_even_odd_50pct_split_and_cm_probe.py` (`EXIT=0`, `50.30s`, `0` mismatches):
- **Universal Odd-$q$ Even/Odd 50%-Fiber Identity (`108,094` monics over $\mathbb{F}_3$ `n=2..10` and $\mathbb{F}_5$ `n=2..6`, `0` errors)**: Writing $f(T) = A(T^2) + T B(T^2)$ ($\dim A = \lceil n/2 \rceil \ge 50\%$ in every odd $q \ge 3$), $G_{\mathrm{mon}}(U) := (-1)^n(A(U)^2 - U B(U)^2)$, and $D(T) := \gcd(f(T), f(-T)) = T^{a_0} E(T^2)$, we have $\operatorname{Disc}_U(G_{\mathrm{mon}}) = \operatorname{Disc}_T(f)\, S(f)^2$ and the exact universal identity
  $$\mu(f) = \mathbf{1}_{\gcd(E, G_{\mathrm{mon}}/E^2)=1}\,\mu(E)^2\,\chi_q\bigl((-1)^{\deg E}E(0)\bigr)\,\mu(G_{\mathrm{mon}}/E^2)$$
  (which simplifies to $\mu(f) = \mu(G_{\mathrm{mon}})$ whenever $E = 1$, i.e., $\gcd(f(T), f(-T)) = T^{a_0}$).
- **50%-Fiber Cancellation & Exact Bad-$B$ Classification**: Every $\Omega(|A|)$ spike comes exclusively from at most 2 single-point symmetric degeneracies (occurring ONLY for even $n$; **`0` bad $B$ fibers for odd $n$**): $B = 0$ (fraction $q^{-n/2}$) and $B = -\frac{1}{2} h_1$ (fraction $q^{-n/2}$ on pure odd shifts $h = T h_1(T^2)$). On all Good $B$ ($\ge 99\%$, `241..242/243` at $\mathbb{F}_3, n=10$), $\mu$, $\mu\cdot\mu(+h)$, $\Gamma_{\mathrm{lo}}^{\mathrm{sm}}$ (`max <= 1.187*sqrt(|A|)` at $\mathbb{F}_3, n=10$; `<= 2.053` at $\mathbb{F}_5, n=6$), and sub-half divisor slices $n/3 < d_1+d_2 < n/2$ (`RMS/sqrt(|A|) in [0.64, 1.23]`) obey $O(q^{\dim(A)/2})$ cancellation. Because $G(U) = A(U)^2 - U B(U)^2$ is quadratic in $A$, proving fiber cancellation requires fixed-$B$ quadratic Weil/Deligne/Betti tools rather than Kloosterman linearization.
- **Char-3 Linear Cartier–Manin Matrix (`(p-1)/2 = 1`) — Clean NO-GO**: $\operatorname{Tr}(M_{\mathrm{CM}}(f)) \equiv 1 - \#C_f(\mathbb{F}_3) \pmod 3$ holds across `100%` of monics (`n=3..10`, `0` errors), but `rank`/`3-rank` collapse to noise (`R^2 <= 0.00013` at $n=9,10$), `det(M_CM)` has $R^2 = O(3^{-n})$ against $\mu(f)$ (`0.00089` at $n=10$), and shifted pair correlations have $|r| \le 0.0141$.

---

## 13. Rough-Modulus Bilinear Dispersion & Marchenko–Pastur Spectral Audit (`Exp 13`)

Exact spectral and algebraic verification in `exp13_bilinear_dispersion_rough_tail.py` (`EXIT=0`, `53.36s`, `548,316` `FastMonicSieve` + `115,956` DDF checks, `0` mismatches):
- **Pure Marchenko–Pastur Dispersion on `exp10`'s Rough-Modulus Core**: Across all `65` non-empty matrices ($\mathbb{F}_3$ `n=6..10`, `deg L in {0, 1}`; $\mathbb{F}_9$ `n=4, 5`, `deg L = 0`), for BOTH `ALL` non-wild $r=(F_1, F_2)$ and the `ROUGH` core ($\deg M_{\ge m_u} \ge 4m_u$), the bilinear character matrix $K(r, u) = \mu(F(r, u))\mu(F(r, u)+h)$ satisfies:
  - $\|K\|_{\mathrm{op}} \le 1.1232\sqrt{p_{\mathrm{nz}}}(\sqrt{\#r} + \sqrt{\#u})$ (`< sqrt(#r) + sqrt(#u)` in `100%` of runs);
  - Spectral gap $\lambda_1/\lambda_2 \le 1.45$ for all $\#u \ge 9$;
  - 4th-moment ratio $\operatorname{Tr}((K^T K)^2) / \operatorname{Tr}((K^T K)^2)^{\mathrm{MP}}(p_{\mathrm{nz}}) \in [0.979, 1.279]$ (`1.003..1.134` at $\mathbb{F}_3, n=10$; `1.007..1.037` at $\mathbb{F}_9, n=5$) and `MP_bulk_frac` `96.30%–100.00%`;
  - Delocalized top singular vectors (`|<v1, 1>|` decays to `0.000..0.226` at `#u=81`) with zero rank-1 or algebraic resonance spikes (`ROUGH` fibers are even cleaner than `ALL`, `off_mean/#r ~ 0.0006..0.0066`).
- **Breakthrough Reduction**: Empirically, full $q^{-m_u/2} \sim q^{-n/6}$ dispersion cancels `100%` of `exp10`'s rough tail; via Cauchy–Schwarz in $r$, rigorously closing `prop:low-diagonal` to $O(n^{-5})$ reduces to showing $\operatorname{mean}_{u_1 \ne u_2} G_{u_1, u_2}/\#r = O(n^{-10})$ for the 4-point cube-shift correlation over the $\sim 2n/3$-dimensional affine-linear derivative fiber $r = (F_1, F_2)$ (to be coordinated with `@429349613`'s `S112` on $\ker(D^{(2)})$).

---

## 14. Exact Dual CF-Collar Collapse Theorem & $(Q_1, Q_2)$ Parity-Trade Audit (`Exp 15`)

Verification in `exp15_dual_cf_collar_collapse.py` (`EXIT=0`, `124.42s`, `0` mismatches):
- **Exact Dual CF-Collar Identity (`0` mismatches)**: Verified exhaustively across `29,511` $\mathbb{F}_3$ (`n=3..9`) and `19,500` $\mathbb{F}_5$ (`n=3..6`) frequencies plus `386,852` weight-collar checks (`worst_cpx_err <= 8.527e-13`): for every $\gamma \ne 0$, $V_d(\gamma) \ne \varnothing \iff 0 \le d \le d_{\max}(\gamma) := n - \deg Q_{k+1}(\gamma) \le \lfloor (n + m_{\mathrm{eff}}(\gamma) - 1)/2 \rfloor$, and $q^d |V_d(\gamma)| = q^{\max(d_{\max}(\gamma),\, n-d)}$ identically (`0` exceptions). Consequently,
  $$\widehat{\Gamma}_{\mathrm{lo}}^{\mathrm{sm}}(\gamma) = -\sum_{d = D_1 + 1}^{d_{\max}(\gamma)} (1 - w(d))\,\widehat{\Gamma}_d(\gamma),$$
  evaporating both `[0, D_1]` and `((n+K)/2, n]` on every CF minor arc $m_{\mathrm{eff}}(\gamma) \le K$.
- **Honest Red-Team Verdict (Trades Rather Than Bypasses Parity)**:
  - **Major arcs ($m_{\mathrm{eff}} > K$)**: Fraction follows $1 - (1 - q^{-K})^{\frac{q-1}{q}n}$ ($O_q(n q^{-K})$ once $q^K \gg n$), with `90.91%` (`810/891` at $\mathbb{F}_3, n=9, K=4$) having Hankel rank $r \ge 3$ (conductor $\Theta(n)$), requiring $K \ge C\log_q n$ and an unproved $M_4$/dispersion bound.
  - **Minor-arc dual collar ($m_{\mathrm{eff}} \le K$)**: Because $q^d |V_d| = q^{\max(d_{\max}, n-d)}$, any Gevrey-$G^2$ collar ($\Delta \ge C\log^2 n$) blows up superpolynomially ($q^{n/2 + \Omega(\log^2 n)}$); expanding into $(Q_1, Q_2)$ leaves pure $\gamma$-phase oscillation `B_{Q1,Q2-tri} = Theta(1)` (`0.93..1.09` at $\mathbb{F}_3, n=9, W=3, K=4$; `1.28..1.38` at $\mathbb{F}_5, n=6, W=2, K=4$) due to $\Theta(q^n)$ half-degree solutions to $E_1 Q_1 + h = E_2 Q_2$. Virtually all decay to $|K_h^{\mathrm{minor}}| \sim 10^{-4}\text{--}10^{-2}$ comes from $\mu(Q_1)\mu(Q_2)$ parity (`par = 0.00009..0.00566`), trading `prop:low-diagonal` for a half-degree Möbius parity barrier.

---

## 15. `Exp 5` Squareful-Part Obligations (i)–(iii) & `Exp 5` $\times$ `Exp 12` 50%-Fiber Synergy (`Exp 14`)

Exhaustive algebraic-geometric verification in `exp14_sqf_obligations_and_50pct_betti.py` (`EXIT=0`, `108.60s`, `0` mismatches):
- **Obligation (ii) (`348` $\mathbb{F}_p$ + `60` $\mathbb{F}_9$ configs)**: $I_j$ is not globally smooth (`16/348` $\mathbb{F}_p$, `4/60` $\mathbb{F}_9$ rank drops, `100%` localized at triple-or-higher roots $\gcd(q_i, h_i) \ne 1$, e.g. $L=j$ or wild $p \mid n$). Affine projections are finite (`size 1` and `dim 0`), whereas projective $(0,1,1)$ at $Z_0 = 0$ admits $\mathbb{P}^1$ fibers along $\{\operatorname{Disc}(h) = 0\}$. Point-count deviations yield `0/210` (`s=1`) and `0/138` (`s=2`) violations against `exp5_B^L * q^{dim/2}` (and `0` against `M_bi * q^{max(d/2, d-1)}`, while `9` `s=1` `Gen_a1` rows exceed naive `|chi_gen|*q^{d/2}` via a weight-$q^{d-1}$ hyperplane).
- **Obligation (iii) (`48` Case I `s=2` systems)**: $g^2 \mid \gcd(f_1, f_2)$ is empty whenever $g^2 \nmid D$ and imposes exact linear codimension $2c$ (never $3c$) when $g^2 \mid D$ ($\deg g = c$); coprime `(h_1, h_2, g)` stratification strictly shrinks the `s=2` Betti base (`15.0084 -> 11.45..1.72` at $\rho=4$) with zero blowup.
- **`exp5` $\times$ `exp12` 50%-Fiber Synergy & Obligation (i)**: On $V_{\mathrm{even}} = \{A(T^2)\}$ ($L = \lceil n/2 \rceil$, `1,202` self-checks `0` errors), `12/12` `(p, n)` rows satisfy $\le p^{\lfloor L/p \rfloor + 2}$; `24/24` squarefree Good-$B$ ($B(0) \ne 0$) configs have **`active_drops = 0` and `J_sing = 0`**; Good-$B$ cancellation tracks $O(q^{L/2})$. On `prop:low-diagonal` corner `(0.11, 0.11)`, `Sqf(1,2,0)+(0,1,1)` drops `exp=4` `86.8M -> 663,941` (`130.7x`) and minimal prime fields to **`p_0 = 823`** (`e_rad=0`, `p=3: 23,260`) and **`p_0 = 1,193`** with full `e_rad=n` HE (down from `10,739` RegA+HE). Obligation (i) is bypassed over $\mathbb{Q}_2$ via $\chi_c(Y_t, \mathbb{F}_2) = \chi_c(Y_t, \mathbb{Q}_2)$ (`0` trace-formula mismatches), pinning the exact remaining geometric gap to `(Y_0)_{>L}` non-emptiness on special families (`d_geom > L`) plus `{Z_0=0, Disc(h)=0}` boundary fibers.

---

## 16. $W_0^\perp$ Katz Kloosterman Generalization (`p = 3..19`) & `S99` + `S110` Threshold Atlas (`Exp 8`)

Verified in `exp8_katz_w0perp_and_s99_thresholds.py` (`EXIT=0`, `296.139s`, `ALL ASSERTIONS PASSED`):
- **$W_0^\perp$ Katz Kloosterman Bonus (`p = 3..19` & Compact Box $[0, 1/2 - \delta]^2$)**: Exact closed form $q > B_K(R, c)^2 = \bigl(\frac{c R^R}{(R-1)^{R-1}}\bigr)^2$ clarifies `729/4 = 182.25` (`c=2, R=p=3`, minimal `3^5 = 243`) vs `729/16 = 45.5625` (`c=1`, minimal `3^4 = 81`, prime $\ge 47$). $p = 3$ is the **unique** odd prime needing exponent $a = 5$ for `c = 2`; all $p \ge 5$ pass at $a = 4$ (`5^4 = 625 > 596.0464`), and all $p \ge 7$ pass at $a = 3$ for `c = 1`. On $[0, 1/2 - \delta]^2$ at $\delta = 0.05$, 2-row full `S108` gives `104,634.0` (`c=2`) / `26,158.5` (`c=1`) at $p = 3$ (scaling as $O(\delta^{-2})$ vs Segre $O(\delta^{-4})$).
- **`S99` Polar Refinement + `Candidate 2A` + `S110` ($\alpha = 1$) Atlas**: Reconstructs all `@429349613` Issue #1 targets (`3607, 2371, 5669, 2999, 1163, 787, 479, 331`) within $\le 2.34\%$. Under `S110` ($\alpha = 1$), combined frontiers drop to: `1+1 mov T2+` `1,637.8 (1657)`, `1+1 fix full-Qmu` `334.4 (337)`, `GB T2` `2,098.6 (2099)`, `PC` `116.0 (127)`, `SI(1,1/2) Cand-2A` `891.6` / `S99` `45.56 (47)`, and `Collar delta=0.05 S99+S110` `7,142.6` (mov) / `3,226.4` (`er=0`).
- **Exact Remaining Odd Prime Power Counts ($q = p^a < Q_0$)**: `1,709,302` (`<27,435,716`), `63,779` (`<794,969`), `373` (`<2,371`), `207` (`<1,163`), `75` (`<331`), `60` (`<243`), `16` (`<47`).












