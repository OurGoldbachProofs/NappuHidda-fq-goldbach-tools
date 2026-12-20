# Wave 2-1 Report: GRH $H$-Adic Engine, Heath-Brown vs. Vaughan Optimization & Off-Diagonal Affine-Chowla Bridge

**Author**: `nap`  
**Exclusive Directory**: `tracks/wave2_grh_hadic_vaughan/`  
**Reproducible Script**: `scripts/exp_wave2_hadic_tii.py` (pure Python 3 stdlib, `python -B -I`, runtime `40.05 s`, exit `0`)  
**Data Artifact**: `results_wave2_t1.json`  
**Epistemic Boundary**: Every claim below is tagged as **(I) Proved / Exact Identity / Verified External Theorem**, **(II) Finite-$N \le 1{,}000{,}020$ Diagnostic** (structural calibration & falsification only — **never** an asymptotic proof), or **(III) Exact Obstruction / Honest No-Go**. Per current 2026 status, Levent Alpöge's Nov 2026 Lean-verified classical RH and Dirichlet GRH proofs (confirmed by Lean FRO / Mathlib Initiative as compiling under standard axioms; still under journal peer review) are treated as established rather than open conjectures; third-party Lean repos such as `Visio-Vanitas/goldbach-chowla` pass `DirichletGRH` as an explicit hypothesis parameter solely because Alpöge's proof is not yet merged into Mathlib. Likewise, `openai/math` Family 007 (fixed-shift $k=2$ ordinary Chowla, $O(X/(\log X)^c)$) and `Vlado-V/ordinary-chowla` (fixed-shift arbitrary-$k$ ordinary Chowla under GRH, qualitative $o(N)$) are acknowledged. Zero PII, UTF-8 without BOM + LF.

---

## Executive Summary (5 Brutally Honest Verdicts)

1. **Major correction to Track 1 — target `(c)` ($\widetilde{M}_1(N) = o(N)$) is already solved under GRH (and unconditionally at $N = 2^k$) in `Visio-Vanitas/goldbach-chowla`:**  
   Primary-source inspection via `gh api` confirms that `goldbach-chowla` **Theorem C** (`paper/main.tex`, Sec. 7.2) proves $\sum_{p < H} \mu(H - p) \ll_\varepsilon \pi(H)/(\log H)^{1/2-\varepsilon}$ (hence $\widetilde{M}_1(H) \ll_\varepsilon H/(\log H)^{1/2-\varepsilon}$) for **all** sufficiently large even $H$ under Quasi-RH (and unconditionally for $\operatorname{rad}(H) \le R_0$), using Lü–Wang–Wu's $z$-sifted Vaughan identity at $U = V = u_1^{1/5}$. Its heavy Type-II engine (`chowla_reflected_type_ii_of_grh` in `lean/GoldbachChowla/VerifiedHarvest.lean`) is **already 100% Lean 4.36.0-verified under explicit `DirichletGRH` with zero `sorry` and standard axioms only** (`ReflectedTypeIIBilinear` accepts *arbitrary* $|b(r)| \le (\log H)^{C_\beta}$); only the ~50-line Vaughan wrapper for Theorem C remains manuscript-only.

2. **Exact single missing theorem separating GRH binary Goldbach–Chowla (already proved in Lean 4.36!) from GRH binary Goldbach `1+1`:**  
   The exact hyperbola identity $G(N) = \sum_{b \le D} (\log b) \widetilde{M}_b(N) + \sum_{a \le M} \mu(a) \sum_{D < b \le (N-1)/a} (\log b) \Lambda(N - ab)$ ($M = \lfloor (N-1)/D \rfloor$) reduces $G(N) = (\mathfrak{S}(N) + o(1))N$ under Dirichlet GRH ($D = N^{1/2+\varepsilon}$, $M = N^{1/2-\varepsilon}$) to the **single missing theorem**:
   $$\sum_{b \le N^{1/2 + \varepsilon}} (\log b) \sum_{\substack{p < N \\ b \mid N - p}} (\log p)\,\mu\!\left(\frac{N - p}{b}\right) = o(N)$$
   (sufficient pointwise version: $|\widetilde{M}_b(N)| = o\!\bigl(N / (b(\log N)^2)\bigr)$ uniformly for $1 \le b \le N^{1/2+\varepsilon}$, $\gcd(b, N) = 1$). Notice the **two** gaps past `goldbach-chowla` Theorem C: (i) a **polylog gap** at $b = 1$ (Theorem C's exceptional tail $2^{-B} \asymp (\log N)^{-1/2+\varepsilon}$ misses $(\log N)^{-2-\varepsilon}$ by $(\log N)^{3/2+\varepsilon}$), and (ii) the **fatal polynomial $b$-range gap** $b \in [N^{o(1)}, N^{1/2+\varepsilon}]$, where the $H$-adic engine collapses completely.

3. **Why `goldbach-chowla`'s $H$-adic minor-arc engine dies on `(a)` and `(b)` — exact modulus collapse:**  
   - **(a) Affine two-point Möbius $\sum_{m < N/d} \mu(m)\mu(N - dm)$**: Ramaré cofactor equality $b(N - dm_1 m_2) = a(N - dr_1 r_2)$ yields $d(bm_1 m_2 - ar_1 r_2) = N(b - a)$, forcing **$d \mid (b - a)$** whenever $\gcd(d, N) = 1$. Since the $H$-adic engine requires $Y \le \exp(2(\log N)^{1/2-\varepsilon/8}) = N^{o(1)}$ (so that $(DY)^{1/(2R)} = O_k(1)$ and path modulus $S \le N^{\delta/100}$), every $d > 3Y$ forces **$b = a$** (pure diagonal, zero off-diagonal saving; Ramaré CS gives $N/\sqrt{dY} \gg N/d$ or trivial union bound $N/d$). Attempting to enlarge $a = u a_0$ with $u \sim d = N^\beta$ ruins the linked-step window spacing by a factor of $d$ (admissible $u$'s sit at spacing $1/d$, not $100 e^{-\lambda_{i_*}}$).
   - **(b) Off-diagonal kernel $C(b_1, b_2; A, N) = \sum_{a \sim A} \mu(N - b_1 a)\mu(N - b_2 a)$** (from CS-in-$a$ inside `Λ`-Vaughan $T_{\mathrm{II}}$): Eliminating $a$ gives $b_2' u_1 - b_1' u_2 = N(b_2' - b_1')$, and Ramaré extraction on $u_2 = N - b_2 a = cq$ yields $b_2(c'mn - crs) = N(b_2 - b_1)(c' - c)$, forcing **$b_2' \mid (c' - c)$** with $b_2' \sim B/g \gg N^{1/4-\delta} \gg Y$ — collapsing identically to $c' = c$!

4. **Heath-Brown $k = 2, 3, 4$ vs. Vaughan $U = V = N^{1/4-\delta}$ under GRH — exact $\theta_{\mathrm{req}}$ floor:**  
   - **Vaughan** ($u + v \le 1/2 - \delta$): exact floor **$\theta_{\mathrm{req}} = 3/4 + \delta/2$** (`net_2tKS = +1/32`, `net_Kuz = +43/256` at $\alpha = 1/2$, `+57/256` at $\alpha = 1/4$).
   - **Heath-Brown $k = 2, 3$** ($Z = N^{1/k}$, strict GRH single-smooth Type-I $\max_i \beta_i > 1/2 + \varepsilon$): drops $\theta_{\mathrm{req}}$ by $1/12$ to the **exact structural floor $\theta_{\mathrm{req}} = 2/3$** (witnessed by $(1/3, 1/3, 1/3)$). Under Track 2's single-pair Kim–Sarnak bound, `2/3` is killed (`net_2tKS = -5/96`), **but under Kuznetsov mean-value scaling it survives strongly** (`net_Kuz = +25/192 = +0.1302` at $\alpha = 1/3$, `+3/32 = +0.0938` at $\alpha = 1/2$).
   - **All $k \ge 2$ under strict GRH single-smooth Type-I**: **$\theta_{\mathrm{req}} = 2/3$ is unbreakable** (because the pure $\tau_3$ box $r_1 = r_2 = r_3 = N^{1/3}$ has $\max \beta_i = 1/3 < 1/2$). Even under a *hypothetical* (unproved for $\mu$/$\Lambda$) $\tau_j$ sum-smooth Type-I killing $\sum_i \beta_i > 1/2 + \varepsilon$, the exact floor follows the odd-partition law $\theta_{\mathrm{req}}^{\mathrm{sum}}(k) = \frac{\lfloor k/2 \rfloor + 1}{2\lfloor k/2 \rfloor + 1}$: `2/3` ($k=2,3$) $\to$ `3/5` ($k=4,5$) $\to$ `4/7` ($k=6,7$, `net_Kuz` at $\alpha=1/2$ is `+1/112`) $\to$ `5/9` ($k=8,9$, balanced `net_Kuz` flips negative to `-1/192`).

5. **Pure-Python verification up to $N = 1{,}000{,}020$ — brutally honest anti-self-deception results:**  
   - **Heath-Brown $k = 3$** (exact prime-log basis: `0` mismatches on $1 \le n \le 1{,}000$; float rel err `7.11e-13` on $n \le 10{,}000$; sample `j3` max abs err `5.33e-14` at $N = 10^6$): unlike `Λ`-Vaughan (where Track 1 found $f_2$'s $+0.95 N$ shift went into `T_{I,1}`), in Heath-Brown $k = 3$ (`R_cut = √N`), **`89.7%–95.5%` of $f_2$'s shift lands directly inside `Res_II_III`** (`+0.8899 N` vs `TypeI = +0.0777 N` at $N = 1{,}000{,}020$), while `f_coin` stays indistinguishable from `true_mu` (`Res = +0.0022` vs `-0.00003`).
   - **Off-diagonal $C(b_1, b_2; A, N)$** ($\beta \in \{1/4, 1/3, 1/2\}$, up to $N = 1{,}000{,}020$): `true_mu` matches `CTRL_rademacher` identically on every metric (`S4/RMT = 1.0508 vs 1.0499`, `off_rms/√na = 0.696 vs 0.694` vs exact `p = 2`-locked shot-noise prediction `0.702`, `fejer/√na = -0.014 vs +0.005`, log-slope of `S4/(σ√(ν·na))` at $\beta = 1/2$ is **`-0.1256`** vs MP theory **`-0.1250`**). Neither Schatten-$S_4$ nor Fejér lag smoothing exposes any power-saving cancellation beyond i.i.d. noise. Meanwhile, subtracting a global constant mean from `f2_raw = μ + μ²` still leaves a massive **arithmetic `p²`-divisibility covariance** (`off_mean/A = +0.133..+0.150`, `rms/√na = 14.51` at $\beta = 1/4$) from the exact `p = 2` lock (for any even $N$ and odd $b_i$, $4 \mid (N - b_1 a) \iff a \equiv N \pmod 4 \iff 4 \mid (N - b_2 a)$, theoretical excess `(4/3 - 1)(6/π²)² = +0.1232`) plus `gcd(b, N)` row heterogeneity (`b = 35` drops from `0.608` to `0.4431`, exact theory `0.4433`).

---

## 1. Primary-Source Audit of `Visio-Vanitas/goldbach-chowla` (`gh api`, read-only) `(I)`

### 1.1 Exact Architecture of the Lean 4.36.0 GRH Binary Goldbach–Chowla Proof

Repository inspected: `Visio-Vanitas/goldbach-chowla` (`default_branch: main`, `pushed_at: 2026-12-08T07:01:11Z`, `leanprover/lean4:v4.36.0`, Mathlib pin `fc4f59e5...`). Modules verified: `README.md`, `paper/main.tex` (1,092 lines), `lean/GoldbachChowla.lean`, `lean/AxiomsAudit.lean`, `lean/GoldbachChowla/HAdicLattice.lean`, `lean/GoldbachChowla/VerifiedHarvest.lean`, `lean/GoldbachChowla/Reductions/Stage{1,2,3}Split.lean`, and the conclusions of `ChowlaMajorArcRoughMoebius.lean`, `ChowlaReflectedTypeICancellation.lean`, `ChowlaMajorArcBilinearForm.lean`.

How `binary_chowla_moebius_of_grh` and `binary_chowla_liouville_of_grh` work end-to-end (zero `sorry`, axioms `[propext, Classical.choice, Quot.sound]` only):

- **Parameter hierarchy** (`paper/main.tex`, eq. (2.1)): for fixed $\varepsilon \in (0, 1)$ and $\mathcal{L} := \log H$,
  $$\alpha = \frac{\varepsilon}{8}, \quad \beta = \frac{1}{2} - \frac{\varepsilon}{8}, \quad \jmath = \frac{\varepsilon}{32}, \quad \varrho = \frac{1}{2}, \quad \zeta = \frac{1+\beta}{2} \;\Bigl(\text{Lean: } \tfrac{3}{4}\Bigr), \quad \gamma = \frac{1}{2} - \frac{\varepsilon}{4}.$$
  Ambient $H$-coprime prime intervals $\mathcal{P}_j^{(H)} = \{p \in (e^{\lambda_j}, e^{2\lambda_j}] : p \nmid H\}$, $\lambda_j = 2^{j-1}\mathcal{L}^\alpha$, $1 \le j \le B := \lfloor \gamma \log \mathcal{L} / \log 2 \rfloor$. Crucially, the active-product scale $Y$ is **strictly subpolynomial**:
  $$e^{\mathcal{L}^{\varepsilon/8}} / 4 \le Y \le \exp\!\bigl(2 \mathcal{L}^{1/2 - \varepsilon/8}\bigr) = H^{o(1)}, \qquad z = \exp(\mathcal{L}^{3/4}) = H^{o(1)}.$$
- **Stage 1 (`Stage1Split.lean`)**: Typical/exceptional split at $3k$ hits in $[0, B)$. Unconditional `chowla_reflected_exceptional_pairs` bounds $\sum E(n)E(H-n) \ll H \cdot 2^{-2B} B^{6k-2} \ll_\varepsilon H / \mathcal{L}^{1-\varepsilon}$ (since $p \nmid H \implies g(p) = 2/p$).
- **Stage 2 (`Stage2TypicalSplit.lean`)**: Smooth–rough Vaughan identity with $W = H^{1/100}$:
  - Type I (`q \le W^5 = H^{1/20}`): `paper/main.tex` Prop. 3.2 uses unconditional Murty–Vatwani (2018) weighted BV; the Lean module `ChowlaReflectedTypeICancellation.lean` takes explicit `hGRH : DirichletGRH` (bounding modulus $q \cdot D_0 \le H^{1/20 + 1/20 + o(1)}$, saving $H^{895/1000}$).
  - Type II (`ReflectedTypeIIBilinear`): bounds
    $$\left|\sum_{\substack{m \in (W^2, H)\\ m=1 \lor P^-(m) > z}} \sum_{\substack{r \in (W^2, H)\\ mr < H,\, \mathrm{pat}_J(H-mr)}} \mu(m)\,b(r)\,f(H - mr)\right| \le C H / \mathcal{L}^A$$
    for **any** real coefficient sequence $b(r)$ satisfying $|b(r)| \le \mathcal{L}^{C_\beta}$ and $f \in \{\mu, \lambda\}$.
  - **Fiber-locked major arcs (`MajorArcBilinear`, `ChowlaMajorArcBilinearForm.lean` under explicit `DirichletGRH`)**: Ramaré extraction inserts $a \in \mathcal{A}^{(H)} \cap [Y, 4Y]$ with $a \mid H - mr$ and applies Cauchy–Schwarz in the cofactor $q = (H - mr)/a \le H/Y$, yielding determinant $bmn - ars = H(b - a)$. Retaining $\mathbf{1}_{H \mid t}$ in **both** major- and minor-arc kernels ($\mathfrak{M}_\theta$: $q \le \mathcal{L}^{A_0}$, $\|\theta - j/q\| \le 2\mathcal{L}^{A_0}/Y$) keeps the major arcs on conductors $Q_g = qH/g$ via Parseval mod $H$, CS mod $qH$, and orthogonal $g = \gcd(n, qH)$ splitting, where `DirichletGRH` (via Hadamard three-circles + sparse character set $|\mathcal{X}_{\mathrm{large}}| = H^{o(1)}$ + Gram duality) crushes them to $O_A(XY \mathcal{L}^{-A})$. *(Remark: In `paper/main.tex` Theorem A, when $\operatorname{rad}(H) \le R_0$, Iwaniec 1974 + Postnikov–Gallagher–Iwaniec + Siegel on conductor $\mid 8 \operatorname{rad}(Q_g)$ eliminates GRH completely!)*
- **Stage 3 (`Stage3MinorSplit.lean`, 100% UNCONDITIONAL, zero GRH!)**: The $H$-adic sublattices $\Lambda_\alpha = \{(\mathsf{x}, \mathsf{y}) \in \mathbb{Z}^2 : \mathsf{y} \equiv \alpha \mathsf{x} \pmod H\}$ make the transition operator $\mathsf{A} = \bigoplus_\alpha \mathsf{A}_\alpha$ **strictly block-diagonal** (zero cross-fiber edges). The reduced basis $\widetilde{G}_H$ has $\det \widetilde{G}_H = -H$, which **cancels $H$ exactly** from $\det(\widetilde{G}_H \mathbf{w}, \widetilde{G}_H \mathbf{w}') = -H \det(\mathbf{w}, \mathbf{w}')$, yields the $R$-independent fiber box bound $\max_\alpha |\Lambda_\alpha^* \cap B| \ll DY$, preserves the transported completion parameter $\widetilde{r}$ and linked-step window $j_1 = \det(\mathbf{w}, \mathbf{w}') = d(a - b) = pU - c$, and closes via `chowla_hadic_fiber_equidistribution` (exact $e \mid H$ Möbius inversion), `chowla_hadic_bad_state_removal`, `chowla_hadic_moment_transfer`, and `chowla_relative_moment_contraction` (`M_R << L^{-2R(E_0+4)}`), provided **$S \le H^{\delta/100}$** and **$(DY)^{1/(2R)} = O_k(1)$** (forcing $\log(DY) \ll \mathcal{L}^\varrho = \mathcal{L}^{1/2}$!).

### 1.2 Exact Diagnosis on Targets `(a)`, `(b)`, and `(c)`

| Target | Result of Applying `goldbach-chowla` $H$-Adic Engine | Exact Structural Mechanism / Failure Point |
| :--- | :--- | :--- |
| **(c) $\widetilde{M}_1(N) = \sum_{n<N} \Lambda(n)\mu(N-n)$** | **ALREADY PROVED** (Theorem C, `paper/main.tex` §7.2; `TypeII` pillar Lean-verified under `DirichletGRH`) | Apply Lü–Wang–Wu's $z$-sifted Vaughan identity with $U = V = u_1^{1/5}$ ($UV = u_1^{2/5} < N^{1/2}$): $-\zeta'/\zeta = G - \zeta' F - \zeta FG + (1/\zeta - F)(-\zeta' - \zeta G)$. $T_1, T_2$ die by BV (or GRH); $T_3 = \sum_{d>U, r>V} \mu(d)R_z(d)(c_V(r)R_z(r))\mu(N-dr)\phi_J(N-dr)$ with $0 \le c_V(r) \le \log r \le \mathcal{L}$ satisfies `ReflectedTypeIIBilinear` **verbatim**. Typical part saves $\mathcal{L}^{-A}$ for every $A > 0$; exceptional tail $\sum_{p<N} E(N-p) \ll_\varepsilon \pi(N)/\mathcal{L}^{1/2-\varepsilon}$ yields $\widetilde{M}_1(N) \ll_\varepsilon N/\mathcal{L}^{1/2-\varepsilon}$! *(Note: only the ~50-line Vaughan wrapper in Lean remains unformalized.)* |
| **(a) $\sum_{m < N/d} \mu(m)\mu(N - dm)$ uniformly for $d \le D$** | **WORKS for $d \le N^{o(1)}$ (up to $\exp(c\mathcal{L}^{\varepsilon/16})$); BREAKS completely for $d = N^\beta$ ($\beta > 0$)** | Ramaré cofactor $q = (N - dm_1 m_2)/a$ yields $d(bm_1 m_2 - ar_1 r_2) = N(b - a)$. When $\gcd(d, N) = 1$, this forces **$d \mid (b - a)$**. Since $a, b \in [Y, 4Y]$ with $Y \le \exp(2\mathcal{L}^{1/2-\varepsilon/8}) = N^{o(1)}$, any $d > 3Y$ forces **$b = a$** (pure diagonal!). Even refined CS over active $q$'s (union size $\le Y \cdot N/(dY) = N/d$) equals the trivial bound $N/d$ (zero saving!). Enlarging $a = u a_0$ with $u \sim d = N^\beta$ to restore off-diagonal pairs violates **both** $(DY)^{1/(2R)} = O_k(1)$ and the **linked-step window**: $d \cdot j_1 = p(ua_0'\ell) - vb_0\ell$ shrinks the step spacing of $u$ on $\mathbb{R}/\mathbb{Z}$ by $1/d$, letting $\sim d$ distinct $u$'s crowd inside the $16/p$ window! |
| **(b) $C(b_1, b_2; A, N) = \sum_{a \sim A} \mu(N - b_1 a)\mu(N - b_2 a)$** (CS-in-$a$ off-diagonal in `Λ`-Vaughan $T_{\mathrm{II}}$; note the prompt wrote "CS-in-$b$" — exact CS-in-$a$ yields $\sum_{b_1 \ne b_2 \sim B} \Lambda(b_1)\Lambda(b_2) C(b_1, b_2; A, N)$, with diagonal $O(N\mathcal{L}^2 / B^{1/2}) = o(N)$ for $B \ge N^{1/4-\delta}$) | **BREAKS completely (both pointwise and averaged over $b_1, b_2 \sim B \in [N^{1/4-\delta}, N^{1/2}]$)** | Eliminating $a$ gives $b_2' u_1 - b_1' u_2 = N(b_2' - b_1')$ ($g = \gcd(b_1, b_2)$, $b_i' = b_i/g$). Splitting $u_1 = mn$ and applying Ramaré $u_2 = cq$ produces $b_2(c'mn - crs) = N(b_2 - b_1)(c' - c)$. Since $\gcd(b_2, N(b_2 - b_1)) = g$ (for $(b_2, N) = 1$), this forces **$b_2' \mid (c' - c)$** with $b_2' \sim B/g \ge N^{1/4-\delta} \gg Y$ — collapsing identically to $c' = c$! Likewise, re-writing the $b_1, b_2$-averaged sum as $\sum_{a \sim A} |\sum_{b \sim B} \Lambda(b)\mu(N - ab)|^2$ does not decouple $q = (N-b_1 a)/c$ from $q' = (N-b_2 a)/c'$; its $L^2$ second moment equals $\|B_\mu\|_{S_4}^4$ (Part 3 below), which is diagonal-dominated for $B \ll N^{1/2-\delta}$ and RMT-flat at $B = N^{1/2}$. |

### 1.3 The Exact Single Missing Theorem (With Exact Exponents!) `(I / III)`

Consider the exact disjoint hyperbola identity for $G(N) := \sum_{1 \le n < N} \Lambda(n)\Lambda(N - n)$ at any $D \ge 1$ with $M := \lfloor (N - 1)/D \rfloor$:
$$G(N) = \underbrace{\sum_{b = 1}^{D} (\log b)\,\widetilde{M}_b(N)}_{\text{Region I (missing)}} + \underbrace{\sum_{a = 1}^{M} \mu(a) \sum_{D < b \le \lfloor (N-1)/a \rfloor} (\log b)\,\Lambda(N - ab)}_{\text{Region II (Dirichlet GRH gives }\mathfrak{S}(N)N + O_\varepsilon(N^{3/2+\varepsilon}/D)\text{)}}.$$
Since the Dirichlet GRH error on Region II is $O_\varepsilon(M N^{1/2+\varepsilon}) = O_\varepsilon(N^{3/2+\varepsilon}/D)$ (which is $o(N)$ iff **$D \gg N^{1/2+\varepsilon}$**), and its main term equals $\sum_{a \le M, (a,N)=1} \frac{\mu(a)}{\varphi(a)}\bigl[N(\log(N/a)-1) - aD(\log D - 1)\bigr] = \mathfrak{S}(N)N + O_\varepsilon(N M^{-1/2+\varepsilon}\log N)$ (because $F(s) = \sum_{(a,N)=1} \mu(a)/(\varphi(a)a^s) = G(s)/\zeta(s+1)$ satisfies $F(0)=0$ and $F'(0) = G(0) = \mathfrak{S}(N)$):

> **Exact Single Missing Theorem (GRH Goldbach–Chowla $\Longrightarrow$ GRH Binary Goldbach `1+1`)**:  
> For some fixed $\varepsilon > 0$ (arbitrary small), as even $N \to \infty$,
> $$\sum_{\substack{1 \le b \le N^{1/2 + \varepsilon} \\ \gcd(b, N) = 1}} (\log b) \sum_{\substack{1 \le p < N \\ b \mid N - p}} (\log p)\,\mu\!\left(\frac{N - p}{b}\right) = o(N)$$
> *(sufficient pointwise form: $|M_b(N)| = o\!\bigl(\frac{N}{b (\log N)^2}\bigr)$ uniformly for $1 \le b \le N^{1/2+\varepsilon}$, $\gcd(b, N) = 1$; degenerate $g = \gcd(b, N) > 1$ contribute $|\widetilde{M}_b(N)| \le (\log N)\log_2 N$ trivially).*

Compare directly with what `Visio-Vanitas/goldbach-chowla` already proves under GRH:
- **Known (Theorem C)**: $|M_1(N)| \ll_\varepsilon N / (\log N)^{1/2 - \varepsilon}$ (single modulus $b = 1$; extends to $b \le \exp(c(\log N)^{\varepsilon/16})$ with character expansion mod $b$, costing $b^{O(1)}$ absorbed by $\mathcal{L}^{-A}$ in the typical part).
- **Gap 1 (Polylog gap even at $b = 1$)**: Theorem C's exceptional tail $2^{-B} \approx (\log N)^{-1/2+\varepsilon}$ misses the required $(\log N)^{-2-\varepsilon}$ by $(\log N)^{3/2+\varepsilon}$ (unless bypassed by a stronger sieve on $E(N-p)$ or by controlling the sum with cancellation across $b$).
- **Gap 2 (Decisive polynomial gap)**: Extending $b$ from $N^{o(1)}$ all the way to **$b \le N^{1/2 + \varepsilon}$**. *(Note: via `Λ`-Vaughan $U = V = N^{1/4-\delta}$ applied directly to $\Lambda(N-p)$ instead of hyperbola, the equivalent single missing theorem is Type-II cancellation of $\Lambda(N - ab)$ for $a \in [N^{1/4-\delta}, N^{3/4+\delta}]$, i.e. $\theta_{\mathrm{req}} = 3/4 + \delta$; via Heath-Brown $k = 2, 3$ below, the level lowers to $\theta_{\mathrm{req}} = 2/3$.)*

---

## 2. Heath-Brown $k = 2, 3, 4, 5, 6$ vs. Vaughan Optimization Under GRH `(I)`

Under Alpöge's 2026 Dirichlet GRH, **every** Type-I sum $\sum_{d \le D} c_d \sum_{r < N/d} (\log r)^j w(N - dr)$ ($w \in \{\mu, \Lambda\}$, $|c_d| \le \tau_k(d)$) is killed with power saving whenever **$D < N^{1/2 - \varepsilon}$**, i.e. whenever some single smooth/log variable has exponent $\beta_s > 1/2 + \varepsilon$.

For Heath-Brown's exact identity ($Z = \lfloor N^{1/k} \rfloor$, so $(1 - \zeta M)^k$ vanishes on ALL $1 \le n \le N$ because $(Z+1)^k > N$):
$$-\frac{\zeta'(s)}{\zeta(s)} = \sum_{j = 1}^{k} (-1)^{j-1} \binom{k}{j} \zeta(s)^{j-1}(-\zeta'(s)) M(s)^j, \qquad M(s) = \sum_{m \le Z} \frac{\mu(m)}{m^s},$$
each term splits into $m_1,\dots,m_j \le Z$ ($\alpha_i \le 1/k$) and $r_1,\dots,r_j$ ($\beta_i \ge 0$) with $\sum \alpha_i + \sum \beta_i = 1$. Define the **sharpest required bilinear/AP level** $\theta_{\mathrm{req}}$ as the worst-case (over all surviving exponent tuples) of $\min_{S} \max\!\bigl(\sum_{i \in S} x_i,\, 1 - \sum_{i \in S} x_i\bigr)$.

### 2.1 Exact Comparison Table (Verified by `Fraction` & Grid Search in Part 4)

| Identity & Type-I Rule | Exact $\theta_{\mathrm{req}}$ | Float | Worst-Case Surviving Witness $(\alpha; \beta)$ | `net_2tKS` (single KS) | `net_Kuz` (edge $\alpha = 1-\theta$) | `net_Kuz` (bal $\alpha = 1/2$) |
| :--- | :---: | ---: | :--- | ---: | ---: | ---: |
| **$\Lambda$-Vaughan** ($U = V = N^{1/4-\delta}$, $UV < N^{1/2-\varepsilon}$) | **$3/4 + \delta/2$** | `0.7500` | $a = N^{1/4-\delta/2}, b = N^{3/4+\delta/2}$ | **`+1/32` (`+0.0313`)** | **`+57/256` (`+0.2227`)** | **`+43/256` (`+0.1680`)** |
| **$\Lambda$-Vaughan asym** ($U = N^{1/3}, V = N^{1/6}$) | $5/6$ | `0.8333` | $a = N^{5/6}, b = N^{1/6}$ (worse!) | `+11/96` (`+0.1146`) | `+121/384` (`+0.3151`) | — |
| **HB $k = 2$** ($Z = N^{1/2}$, single- or sum-smooth) | **`2/3`** | `0.6667` | $(1/3, 1/3;\; 1/3, 0)$ | `-5/96` (`-0.0521`) | **`+25/192` (`+0.1302`)** | **`+3/32` (`+0.0938`)** |
| **HB $k = 3$** ($Z = N^{1/3}$, single- or sum-smooth) | **`2/3`** | `0.6667` | $(1/3, 1/3, 1/3;\; 0,0,0)$ ($\mu^{*3}$) | `-5/96` (`-0.0521`) | **`+25/192` (`+0.1302`)** | **`+3/32` (`+0.0938`)** |
| **HB $k = 4$** (strict GRH single-smooth $\max \beta_i \le 1/2$) | **`2/3`** | `0.6667` | $(\emptyset;\; 1/3, 1/3, 1/3, 0)$ ($\tau_3$!) | `-5/96` (`-0.0521`) | **`+25/192` (`+0.1302`)** | **`+3/32` (`+0.0938`)** |
| **HB $k = 4, 5$** *(hyp. $\tau_j$ sum-smooth $\sum \beta_i \le 1/2$)* | **`3/5`** | `0.6000` | $(1/5, 1/5, 1/5, 1/5;\; \beta=1/5)$ | `-19/160` (`-0.1188`) | **`+9/160` (`+0.0563`)** | **`+11/320` (`+0.0344`)** |
| **HB $k = 6, 7$** *(hyp. $\tau_j$ sum-smooth $\sum \beta_i \le 1/2$)* | **`4/7`** | `0.5714` | $(6\times 1/7;\; \beta=1/7)$ | `-33/224` (`-0.1473`) | **`+11/448` (`+0.0246`)** | **`+1/112` (`+0.0089`)** |
| **HB $k = 8, 9$** *(hyp. $\tau_j$ sum-smooth $\sum \beta_i \le 1/2$)* | **`5/9`** | `0.5556` | $(8\times 1/9;\; \beta=1/9)$ | `-47/288` (`-0.1632`) | `+1/144` (`+0.0069`) | **`-1/192` (`-0.0052`)** |

*(Exact rational grid checks in JSON: $k=2,3$ step `30`/`60`; $k=4$ single-smooth step `24`, sum-smooth step `60`; $k=5$ sum-smooth step `30`; $k=6$ sum-smooth step `21`.)*

### 2.2 Exact Proofs of the Structural Floors `(I)`

- **Why Vaughan hits $3/4 + \delta/2$**: $u + v \le 1/2 - \delta \implies \min(u, v) \le 1/4 - \delta/2 \implies \max(1-u, 1-v) \ge 3/4 + \delta/2$. Any asymmetric choice ($u \ne v$) pushes one endpoint closer to $0$ (raising $\theta_{\mathrm{req}}$ toward $1$).
- **Why Heath-Brown $k = 2, 3$ drops to $2/3$ and hits a hard floor there for ALL $k \ge 2$ under strict GRH**:
  - *Upper bound ($k = 2, 3$)*: Given nonnegative $x_i$ summing to $1$ with $\max_i x_i \le 1/2 + \varepsilon$ (and for $k = 3$, at most one variable $> 1/3$ since $\alpha_i \le 1/3$): if $x_{(1)} \ge 1/3$, take $S = \{1\}$ giving $[1/3, 1/2+\varepsilon]$; otherwise $x_{(1)} < 1/3$, so the shortest prefix with sum $\ge 1/3$ automatically has sum $< 2/3$. Thus **every** surviving box admits a bipartition $(A, B)$ with $N^{1/3} \le A \le B \le N^{2/3}$!
  - *Lower bound (ALL $k \ge 2$, strict single-smooth GRH Type-I)*: For $k = 2$, $(m_1, m_2, r_1, r_2) = (N^{1/3}, N^{1/3}, N^{1/3}, 1)$; for all $k \ge 3$, the $j = 3$ term contains $(m_i = 1;\; r_1 = r_2 = r_3 = N^{1/3})$ (a pure $\tau_3$ smooth sum, untouched by single-smooth GRH Type-I!). No bipartition of $\{1/3, 1/3, 1/3\}$ achieves max side $< 2/3$.
- **Odd-partition formula under hypothetical sum-smooth Type-I ($\sum \beta_i \le 1/2$, NOT implied by GRH for $\mu$/$\Lambda$)**: Letting $m = \lfloor k/2 \rfloor$ and $2m + 1$ be the smallest odd integer $\ge k$, placing $k$ copies of $\frac{1}{2m+1} \le \frac{1}{k}$ on $\alpha_i$ and the remaining $\frac{2m+1-k}{2m+1} \in \{0, \frac{1}{2m+1}\} \le \frac{1}{2}$ on $\beta$ gives the lower bound $\frac{m+1}{2m+1}$ (verified tight on grids for $k = 2..6$, and matching the greedy upper bound $\frac{1}{2} + \frac{1}{2k} = \frac{m+1}{2m+1}$ identically for all odd $k = 2m+1$).
- **Exact interaction with Track 2's Kuznetsov thresholds** ($\theta_{\mathrm{KS}} = 7/64$, $\delta_{\mathrm{exc}} = \max(0, \alpha + (\theta - 1)/2)$):
  - Single-pair Kim–Sarnak (`2θ_KS = 7/32`) threshold: $\theta > \mathbf{23/32 = 0.71875}$ — passes Vaughan (`3/4`) barely (`+1/32`), **kills** Heath-Brown $k = 2, 3$ (`2/3`).
  - Kuznetsov mean-value threshold at edge $\alpha = 1 - \theta$: $\theta - 1/2 > \frac{7}{32}\cdot\frac{1-\theta}{2} \iff \theta > \mathbf{39/71 \approx 0.54930}$.
  - Kuznetsov mean-value threshold at balanced $\alpha = 1/2$: $\theta - 1/2 > \frac{7}{32}\cdot\frac{\theta}{2} \iff \theta > \mathbf{32/57 \approx 0.56140}$ — which **explains precisely** why `HB k=6,7` (`4/7 = 0.57143`) stays positive (`+1/112`) while `HB k=8,9` (`5/9 = 0.55556`) flips negative (`-1/192`)!

*(Caveat: positive `net_Kuz` only means the exceptional spectrum does not destroy the excess $\theta_{\mathrm{dist}} - 1/2$ in a bilinear Kloosterman sum; it does **not** supply an unconditional proof of distribution level $\theta_{\mathrm{dist}} = 2/3$ or $3/4$ for primes or Möbius!)*

---

## 3. Deterministic Pure-Python Verification up to $N = 1{,}000{,}020$ `(II)`

### 3.1 Part 0 — Exact Self-Tests (`PASS`)

- Linear sieve (`spf`, `μ`, `λ`, `Λ`) vs. trial division on `1..400`: **`0` mismatches**; $\pi(10^6) = 78{,}498$.
- **Heath-Brown $k = 3$ exact prime-log basis** (`n ≤ 1,000`, `Z = floor(n^{1/3})`): **`0` mismatches** (exact integer coefficients of $\log p$).
- Heath-Brown $k = 3$ float64 check (`n ≤ 10,000`, `Z = 21`): max abs err `2.30e-12`, **max rel err `7.11e-13`** (`< 1e-12`).
- `j = 2` split check (`R_cut = floor(√n)`): max abs err `8.67e-13`, **max rel err `2.59e-13`**.
- `G(N)` hyperbola identity (`N = 2010`): abs err `1.00e-11`; twin-prime constant $2C_2 = 1.32032354$.

### 3.2 Part 1 — Exact Heath-Brown $k = 3$ Decomposition of $\widetilde{M}_1(N)$ (`R_cut = ⌊√(N-1)⌋`)

*(Values divided by $N$; `j3` independent divisor-sum sample check max abs err `3.73e-14..7.82e-14` across all 4 scales; `hb_sum_err ≤ 5.76e-13` everywhere.)*

| $N$ | $Z$ | `true_mu` `T1` | `true_mu` `Res` | `true_mu` `tot` | `f2_adv` `T1` | `f2_adv` `Res` | `f2_adv` `tot` | `f_coin` `T1` | `f_coin` `Res` | `CTRL_rad` `tot` | `ΔRes / Q₁` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `100,020` | `46` | `-0.00743` | `+0.00453` | `-0.00290` | `+0.07734` | **`+0.86474`** | `+0.94208` | `-0.00218` | `-0.00934` | `-0.01571` | **`91.0%`** |
| `200,010` | `58` | `-0.00233` | `-0.00344` | `-0.00576` | `+0.09458` | **`+0.84471`** | `+0.93929` | `-0.02741` | `+0.00773` | `-0.00166` | **`89.7%`** |
| `500,010` | `79` | `-0.02058` | `+0.01132` | `-0.00926` | `+0.02250` | **`+0.93554`** | `+0.95804` | `-0.03466` | `+0.02739` | `-0.01032` | **`95.5%`** |
| `1,000,020` | `100` | `-0.00660` | `-0.00003` | `-0.00662` | `+0.07109` | **`+0.88987`** | `+0.96096` | `-0.01378` | `+0.00220` | `+0.00033` | **`92.0%`** |

**Individual `f2 - true` component cancellations at $N = 1{,}000{,}020$** (note `Q₁/N` jumped from `0.9450` at `100k, 200k` where $7 \nmid N$ to `0.9676` at `500k, 1M` where $7 \mid N$, matching exact singular-series factor `42/41`: `0.9450 × 42/41 = 0.9680`!):
- GRH-killed Type-I pieces cancel tightly: `j1_TypeI = +3.6427`, `j2_TypeI = -7.0921`, `j3_TypeI = +3.5271` $\to$ sum **`+0.0777 N`** (`8.0%`).
- Residual Type-II/III pieces carry the parity adversary: `j2_Res = +2.6867`, `j3_Res = -1.7968` $\to$ sum **`+0.8899 N`** (`92.0%`).
- Contrast with Track 1's `Λ`-Vaughan (`U = V = N^{1/4}`): in Vaughan, `f2`'s shift sits mainly in `T_{I,1}` (`+1.50 N`), whereas in Heath-Brown $k = 3$ the `j = 1, 2, 3` Type-I pieces self-cancel so **`90%–96%` lands directly inside the residual Type-II/III zone**. Meanwhile, `f_coin` (`2 B_m μ(m)`) shows zero systematic shift (`Res = +0.00220` at `1M`), confirming that `f2`'s $+0.89 N$ spike is a genuine parity correlation with $N$ rather than a variance artifact.

### 3.3 Part 2 — Exact Binary Goldbach $G(N)$ Hyperbola Bridge (`D = ⌊√N⌋`)

| $N$ | $D = M$ | `G/N` | $\mathfrak{S}(N)$ | `G/S(N)N` | `reg1_Mb/N` | `reg1_L1/N` | `reg1_f2_shift/N` | `reg2_GRH/N` | `main_formula/N` | `reg2 - main` | `Mb_cop_rms` | `rel_err` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `100,020` | `316` | `3.5084` | `3.5230` | `0.9959` | `-0.9037` | `0.9048` | `-2.6629` | `+4.4121` | `+4.4180` | `-0.0060` | `0.3449` | `1.57e-14` |
| `200,010` | `447` | `3.5923` | `3.6149` | `0.9938` | `-0.8690` | `0.8700` | `-2.7072` | `+4.4613` | `+4.4620` | `-0.0007` | `0.3107` | `4.37e-14` |
| `500,010` | `707` | `4.2334` | `4.2268` | `1.0016` | `-1.0575` | `1.0578` | `-3.2420` | `+5.2909` | `+5.2869` | `+0.0040` | `0.3771` | `3.54e-14` |
| `1,000,020` | `1000` | `4.2328` | `4.2268` | `1.0014` | `-0.9289` | `0.9290` | `-3.3711` | `+5.1617` | `+5.1657` | `-0.0040` | `0.3182` | `1.44e-13` |

**Why `reg2_GRH/N = +5.162` sits `+0.935` above $\mathfrak{S}(N) = 4.227$ at $N = 10^6$ (exact diagnostic check)**: The partial sum $s_0(M) = \sum_{a \le M, (a,N)=1} \mu(a)/\varphi(a)$ decays slowly with Mertens oscillation (`M=100: +0.3425`, `M=1000: +0.0735`, `M=10000: +0.0125`, `M=100000: +0.0019`), contributing $s_0(1000)(\log N - 1) = +0.9418$ alongside $s_1(1000) = +3.6219$ and edge term $+0.6020$ (total **`+5.1657`**, matching `reg2_GRH = +5.1617` to `0.004`!). Region I (`reg1_Mb = -0.9289 N`) cancels this exact $+0.93 N$ finite-$M$ Mertens overshoot.

### 3.4 Part 3 — Off-Diagonal Affine-Chowla $C(b_1, b_2; A, N)$ & Schatten-$S_4$ / Fejér Diagnostics

Box: $b \in [0.5 B, 1.5 B]$ with $(b, 6) = 1$, $a \in [0.30 A, 0.60 A]$, $A = N/B$ (so $0.10 N \le N - ab \le 0.85 N$ everywhere; `off_rms_over_sqrtA` divides by $\sqrt{n_a}$).

| $N$ | $\beta$ | $\nu$ | $n_a$ | `S4/RMT` (`true` / `rad` / `f_coin` / `f2` / `f2c`) | `true S4/(σ√UV)` | `off_rms/√na` (`true` / `rad` / `f_coin` / `f2c`) | `off_mean/A` (`true` / `rad` / `f2c`) | `fejer/√na` (`true` / `rad` / `f2c`) |
| ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: | :---: |
| `100,020` | `0.25` | `6` | `1687` | `1.000 / 1.000 / 1.000 / 1.171 / 1.035` | `0.6393` | `0.510 / 0.819 / 1.146 / 6.003` | `+0.0023 / -0.0040 / +0.1417` | `+0.370 / -0.224 / +4.965` |
| `100,020` | `0.333` | `15` | `646` | `1.003 / 1.003 / 1.003 / 1.355 / 1.087` | `0.5125` | `0.700 / 0.697 / 1.375 / 3.704` | `-0.0013 / +0.0001 / +0.1378` | `-0.011 / -0.146 / +2.713` |
| `100,020` | `0.50` | `105` | `95` | `1.052 / 1.051 / 1.056 / 1.778 / 1.283` | `0.3959` | `0.712 / 0.711 / 1.461 / 1.735` | `-0.0005 / +0.0000 / +0.1495` | `-0.018 / +0.008 / +1.416` |
| `500,010` | `0.25` | `8` | `5641` | `1.002 / 1.002 / 1.003 / 1.216 / 1.046` | `0.5962` | `0.649 / 0.802 / 1.280 / 10.428` | `-0.0018 / -0.0028 / +0.1331` | `-0.089 / +0.310 / +7.680` |
| `500,010` | `0.333` | `27` | `1890` | `1.002 / 1.003 / 1.003 / 1.529 / 1.156` | `0.4413` | `0.688 / 0.755 / 1.398 / 6.380` | `-0.0011 / +0.0017 / +0.1407` | `-0.122 / +0.255 / +5.476` |
| `500,010` | `0.50` | `235` | `212` | `1.051 / 1.050 / 1.051 / 2.129 / 1.466` | `0.3234` | `0.693 / 0.691 / 1.398 / 2.331` | `-0.0004 / -0.0002 / +0.1439` | `+0.001 / +0.002 / +2.078` |
| `1,000,020` | `0.25` | `11` | `9487` | `1.002 / 1.002 / 1.001 / 1.293 / 1.071` | `0.5501` | `0.568 / 0.687 / 1.288 / 14.511` | `+0.0011 / +0.0003 / +0.1439` | `+0.128 / +0.114 / +10.752` |
| `1,000,020` | `0.333` | `33` | `3000` | `1.002 / 1.002 / 1.002 / 1.592 / 1.183` | `0.4193` | `0.673 / 0.684 / 1.373 / 7.918` | `-0.0001 / -0.0003 / +0.1388` | `-0.030 / +0.074 / +6.886` |
| `1,000,020` | `0.50` | `333` | `300` | **`1.051 / 1.050 / 1.051 / 2.307 / 1.561`** | **`0.2965`** | **`0.696 / 0.694 / 1.394 / 2.671`** | **`-0.0002 / +0.0000 / +0.1407`** | **`-0.014 / +0.005 / +2.401`** |

*(All 12 `(N, β)` boxes and lag/coprimality splits are recorded verbatim in `results_wave2_t1.json`.)*

**Three exact anti-self-deception discoveries in Part 3**:
1. **Zero excess cancellation in `true_mu` over i.i.d. Rademacher**: Across all 12 `(N, β)` boxes, `true_mu` tracks `CTRL_rademacher` identically (`S4/RMT` agrees to `0.001`; `off_rms/√na` matches exact `p = 2`-locked shot-noise $\sqrt{(4/3)(6/\pi^2)^2} = 0.7020$ at `0.696 vs 0.694`; `f_coin_mu` is exactly $2\times$ at `1.394`). At $\beta = 0.50$, the log-slope of `true S4/(σ√(ν·na))` from `100,020` to `1,000,020` is **`-0.1256`** vs. Marchenko–Pastur theory **`-0.1250`** ($N^{-1/8}$). Neither Schatten-$S_4$ nor Fejér lag smoothing detects hidden power-saving structure in $C(b_1, b_2; A, N)$.
2. **Exact `p = 2` squarefree covariance lock explains why `f2_centered` still explodes**: Subtracting the global mean `μ²_box_mean` fails to kill `f2` (`off_mean/A = +0.133..+0.150`, `rms/√na = 14.511` climbing as $\sqrt{n_a}$!). Because $N$ is even and all $b_i$ are odd, $4 \mid (N - b_1 a) \iff a \equiv N \pmod 4 \iff 4 \mid (N - b_2 a)$ (i.e. $a \equiv 0 \pmod 4$ when $4 \mid N$, and $a \equiv 2 \pmod 4$ when $2 \parallel N$!), locking the $p = 2$ squarefree events together and creating an intrinsic positive covariance $\bigl(\frac{4}{3} - 1\bigr)(6/\pi^2)^2 = \mathbf{+0.1232}$ (plus minor `p = 3, 5, 7` terms $\implies$ `+0.141`). Note why Track 1 Table 4.4 did not see this: imposing `(a, 6) = 1` forced $a$ odd, preventing $a \equiv N \pmod 4$ completely.
3. **Exact `gcd(b, N)` row heterogeneity**: At $N = 1{,}000{,}020, \beta = 0.25$, rows coprime to $N$ have `mean_mu2 ∈ [0.6081, 0.6097]`, whereas `b = 25` ($5 \parallel N, 25 \mid b$) jumps to **`0.6318`** (exact theory $\frac{6}{\pi^2}\cdot\frac{25}{24} = 0.6333$) and `b = 35` ($5, 7 \parallel N$ and $5, 7 \parallel b$) drops to **`0.4431`** (exact theory $\frac{6}{\pi^2}\cdot\frac{35}{48} = 0.4433$).

---

## 4. Concrete Action Recommendations for Wave 2+ Marathon

1. **Close the paperwork loop on `M_1(N)` immediately (do NOT re-prove it!)**: Treat $\widetilde{M}_1(N) \ll_\varepsilon N/(\log N)^{1/2-\varepsilon}$ under GRH (and unconditionally at $N = 2^k$) as solved by `Visio-Vanitas/goldbach-chowla` Theorem C (citing `chowla_reflected_type_ii_of_grh` in Lean 4.36.0). If desired, a quick Lean sub-task can add the ~50-line $z$-sifted Vaughan wrapper on top of `chowla_reflected_type_ii_of_grh` to formalize Theorem C end-to-end.
2. **Focus 100% of remaining GRH binary Goldbach research on the exact missing bridge**: Either (i) push $\widetilde{M}_b(N)$ uniformity past $b = N^{o(1)}$ toward $b = N^{1/2+\varepsilon}$ (requiring a fundamentally new idea beyond `goldbach-chowla`'s subpolynomial $Y \le \exp(2\mathcal{L}^{1/2-\varepsilon/8})$ engine — specifically beating the $b \mid (c' - c)$ diagonal collapse and linked-step window loss), or (ii) attack the residual **Heath-Brown $k = 2, 3$ Type-II/III frontier at $\theta_{\mathrm{req}} = 2/3$** (e.g. `m_1, m_2, m_3 ~ N^{1/3}` or `r_1, r_2, r_3 ~ N^{1/3}`), which shaves $1/12$ off Vaughan's $3/4$ while staying cleanly inside Track 2's Kuznetsov mean-value window (`net_Kuz = +0.0938..+0.1302`).
3. **Always guard $C(b_1, b_2; A, N)$ diagnostics with `(a, 2) = 1` (or `Q_0 = 210` peeling) and `CTRL_rademacher` + `f_coin`**: otherwise the `p = 2` squarefree covariance lock (`+0.1232`) and `gcd(b, N)` row heterogeneity masquerade as parity signals after centering.

---

## File Manifest

- `tracks/wave2_grh_hadic_vaughan/WAVE2_T1_REPORT.md` (this report)
- `tracks/wave2_grh_hadic_vaughan/scripts/exp_wave2_hadic_tii.py` (standalone pure-Python 3 stdlib, exit `0`)
- `tracks/wave2_grh_hadic_vaughan/results_wave2_t1.json` (full numerical & exact-`Fraction` data artifact)
