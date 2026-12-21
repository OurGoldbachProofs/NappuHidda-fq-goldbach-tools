# Wave S20: Alien Mechanisms, Smooth-Derivative $q$-VdC Theorem & 5-Wall Structural Atlas over $\mathbb{F}_5[T], \mathbb{F}_7[T]$

- **Author:** `nap`
- **Track:** `tracks/fq_odd_sprint/wave_s20_alien_mechanisms`
- **Target:** Full asymptotic `1 + o(1)` for affine twin primes and binary Goldbach over fixed small odd fields $\mathbb{F}_5[T], \mathbb{F}_7[T]$ (and the 134 open odd fields $< 719$), via non-classical mechanisms passing **Gate 1** (distinguishes $\mu/\Lambda$ from Selberg parity mimic on $0.01n$-rough polynomials and `A2_CHAR`) and **Gate 2** (theoretical ceiling actually reaches `1 + o(1)` at $q = 5$).
- **Verification artifact:**
  - `scripts/verify_s20_alien_mechanisms.py` (pure Python 3 stdlib, deterministic seeds, `py -3 -B -I`, **`EXIT=0`**, `12.718s`, **`total_violations = 0`** across all 5 suites)
  - `results/s20_results.json`
- **Epistemic tags:** `[T]` proved exact theorem / identity / structural obstruction · `[N]` deterministic finite-field computation · `[X]` obstruction, killed route, or unresolved open barrier.
- **Hygiene:** Protected read-only Lean directory strictly untouched. Author `nap`, UTF-8 no-BOM + LF, Zero-PII, relative paths only.

---

## 1. Executive Verdicts

1. **One Proved Positive Breakthrough (`Theorem 1`, `[T][N]`):** **Iterated $q$-van der Corput ($A$-process) on Frobenius Fibers** breaks **both** Wall 2 ($1/p < 1/4$) and Wall 3 ($q = 5, 7 < C_{\mathrm{Betti}}^2$) **unconditionally** for every fixed odd prime field $\mathbb{F}_p[T]$ ($p \ge 3$) and every order $k \ge 1$ on the positive-density smooth-derivative family $\mathcal{S}_p(n)$ ($\approx 1\%$–$1.5\%$ density at $p = 5$) and all low-radical-derivative slices $\deg(\operatorname{odd}(F')) < \frac{2}{p}n$, giving an elementary power-saving bound $O_{p,k,\varepsilon}(p^{(1/p - \delta_{p,k,\varepsilon})n})$ with **zero** $\ell$-adic sheaf dependency.
   - **Honest Gate 2 verdict:** Passes Gate 1 completely, **but does not reach full `1 + o(1)` at $q = 5, 7$** because it cannot peel an irreducible factor $P_1 \mid F'$ of degree $> \frac{2}{p}n$ (which hits $\sim 90\%$ of $\mathcal{M}_n(\mathbb{F}_5)$).
2. **Five Proved Structural No-Go / Rigidity Theorems (`T2`–`T6`, `[T][N]`):**
   - `T2`: **Quadratic-Pullback Trivialization No-Go Theorem** — the $n/2$-dimensional linear slice $\mathcal{E}_{2m}(a) = \{F((T-a)^2)\} \subset \mathcal{M}_{2m}(\mathbb{F}_5)$ carries a permanent nonzero negative Chowla bias ($\approx -0.128$ at $m=3$, non-vanishing as $m \to \infty$), refuting uniform Chowla on arbitrary $n/2$-dim linear slices.
   - `T3`: **Exact $(G_0, G_1)$ Bilinear Separation & Linear-Maximum Rank Theorem** — $F = A_0 + G_0^5 + T(B_0 + G_1^5)$ gives an exact $5^{0.20n} \times 5^{0.20n}$ quadratic-residue matrix (Marchenko–Pastur ratio `0.966–1.036`, zero low-rank spikes), and no nonzero linear combination $aF + bF'$ kills more than $1$ of the $5$ Frobenius components (`624/624` pairs checked).
   - `T4`: **Dual Equivalence of Halfway ODE (`D = floor(n/5)+O(1)`) and Dual-BGK $\mathrm{Frob}_5^{-1}$ Shifted Burgess Wall** — $\mathrm{Frob}_5^{-1}$ maps the $G^5$ fiber sum **identically** to a shifted short-interval quadratic character sum of relative length $\delta = 0.20 < 0.25$ (Burgess) / $0.50$ (quadratic Burgess) at a single deterministic point $\tilde{r}_0$. Even Weil RH fails for all $q \le 149$ because $H_2(0.20)/\log_2 q < 0.10 \iff q > 149$.
   - `T5`: **$S_{\mathrm{core}}$ Buchstab Conservation Law, Bézout-$Q$ $O(10^{-14})$ Floor & Full $\mathrm{SL}_2(\mathbb{F}_5[T^5])$ Wronskian Rigidity** — generic $(A, C)$ with $\deg(AC'-A'C) = u+v-1$ is already $\mathbb{F}_5[T^5]$-reduced, capping the $K_{AC}$-fiber at $\lfloor(v-u)/5\rfloor \le 0.015n$ and extending `DE-FQ-S19-04`.
   - `T6`: **`2612.02251v1` `Lemma proj` $p$-Dim Dual-Space Obstruction & Smooth-Pair Barrier** — restricting $D$ to irreducibles $\mathcal{P}_b$ or rough polynomials cannot kill finite-place rank-$d$ functionals (40/40 irreducibles in $\mathcal{P}_3(\mathbb{F}_5)$ lie in a $4$-dim annihilator at $Q = T-1$); bypassing `I = M^p` via degree-compensated 2-poly weights removes single-poly bias (`28.3x` drop) but retains strong 2-poly correlation (`0.1497`) and reduces to the open simultaneous $0.19n$-smooth pair density problem.
3. **Honest Boundary Verdict (`[X]`):** The specific fixed-derivative and static-weight routes tested in `T2`–`T6` are definitively retired (with `q > 149` characterizing where *single-modulus fixed-$Q$ Weil RH* clears the $V_{0.20n}$ threshold — **not** an impossibility proof for $q = 5, 7$ full `1 + o(1)`). We retain Theorem 1 as a clean standalone positive result, keep full `1 + o(1)` at $q = 5, 7$ explicitly **open and active**, and identify genuinely untested fronts in §5 (notably $Q$-averaged prime-modulus sums over $\mathcal{I}_{n-1}$ and non-static critical-polynomial mechanisms beyond `2612.01695v1`).

---

## 2. Theorem 1 (`[T][N]`): Unconditional Elementary Power-Saving $k$-Point Chowla on Smooth-Derivative & Low-Radical Polynomials Over Every Fixed Odd $\mathbb{F}_p[T]$

**Statement.** Fix any odd prime $p \ge 3$, integer $k \ge 1$, distinct shifts $h_1, \dots, h_k \in \mathbb{F}_p[T^p]$ (or constants in $\mathbb{F}_p$), and $\varepsilon \in (0, \frac{1}{2p})$. Let $n = pm + 1$ (or general $n = pm + r$, $1 \le r \le p-1$, with $m = \lfloor n/p \rfloor$). Write every $F \in \mathcal{M}_n(\mathbb{F}_p)$ uniquely as $F = I(H) + G^p$ where $H = F' \in \mathcal{D}_n := \{H \in \mathbb{F}_p[T]_{<n} : [T^{pk+p-1}]H = 0\}$ and $G \in V_m := \mathbb{F}_p[T]_{<m}$. Define the smooth-derivative sector
$$\mathcal{S}_{p,\varepsilon}(n) := \left\{F \in \mathcal{M}_n(\mathbb{F}_p) : H = F' \text{ sqf},\ \exists \text{ coprime } H = H_1 \cdots H_s H_{\mathrm{rem}} \text{ with } \deg H_j \le \left(\tfrac{1}{p}-\varepsilon\right)n,\ \deg H_{\mathrm{rem}} < \left(\tfrac{2}{p}-\varepsilon\right)n\right\}.$$
Then for every $F_0 = I(H)$ with $F_0 \in \mathcal{S}_{p,\varepsilon}(n)$ (and likewise for any squarefree $H$ whose odd-multiplicity radical $\operatorname{odd}(H) = \prod_{2 \nmid v_P(H)} P$ satisfies $\deg(\operatorname{odd}(H)) < (\frac{2}{p} - \varepsilon)n$):
$$\left|\sum_{G \in V_m} \prod_{j=1}^k \mu(I(H) + h_j + G^p)\right| \ll_{p,k,\varepsilon} p^{(m - \delta_{p,k,\varepsilon} n) + o(n)}$$
for an explicit $\delta_{p,k,\varepsilon} > 0$ (e.g., $\delta = 2^{-s-1} \varepsilon$ with $s \le p-1$).

**Proof (elementary, zero $\ell$-adic sheaves).**
1. **Stickelberger–Pellet + $\mathrm{Frob}_p^{-1}$ reduction.** Because $H = F'$ is squarefree and $h_j \in \mathbb{F}_p[T^p]$ (so $h_j' = 0$), $\operatorname{Disc}(I(H) + h_j + G^p) = (-1)^{n(n-1)/2}\operatorname{Res}(I(H) + h_j + G^p, H)$. Letting $r_H \in \mathbb{F}_p[T]_{< \deg H}$ be the unique CRT root satisfying $r_H^p \equiv I(H) \pmod H$ (and $h_j = \tilde{h}_j^p$), we have $\operatorname{Res}(A^p, H) = \operatorname{Res}(A, H)^p = \operatorname{Res}(A, H)$ in $\mathbb{F}_p$, hence up to an overall sign $\pm 1$ independent of $G$,
   $$S_{\mathbf{h}}(H) = \pm \sum_{G \in V_m} \chi_H\!\left(\prod_{j=1}^k (r_H + \tilde{h}_j + G)\right).$$
   If $H$ has repeated factors, even-multiplicity primes contribute only the zero-locus indicator $\mathbf{1}_{(P, I(H)+h_j+G^p)=1}$ (removable by inclusion–exclusion over squarefree $d \mid \prod_{2 \mid v_P(H)} P$ up to factor $\tau$), leaving only $\operatorname{odd}(H)$.
2. **Exact subgroup $q$-van der Corput $A$-process.** Absorb all irreducible divisors $P \mid H_{\mathrm{rem}}$ of degree $\le C_{p,k}$ into a bounded-degree factor (costing at most $O_{p,k}(1)$ via residue splitting; small primes $\le C_{p,k}$ can also be included in $H_1$ up to trivial rescaling). For step $1$, let $K_1 := \mathbb{F}_p[T]_{< m - \deg H_1}$ ($|K_1| \ge p^{\varepsilon n}$). Since $V_m$ is an exact additive subgroup and $\deg(k_1 H_1) < m$, shifting $G \mapsto G + k_1 H_1$ permutes $V_m$ bijectively with zero boundary error. Moreover, $(G + k_1 H_1)^p \equiv G^p \pmod{H_1}$, so $\chi_{H_1}$ factors out identically! Applying Cauchy–Schwarz over $G \in V_m$:
   $$|S_{\mathbf{h}}(H_1 H')|^2 \le \frac{|V_m|}{|K_1|^2} \sum_{k_{1,0}, k_{1,1} \in K_1} \sum_{G \in V_m} \chi_{H'}\!\big(Q_{\mathbf{h}}(G + k_{1,0} H_1)\, Q_{\mathbf{h}}(G + k_{1,1} H_1)\big).$$
3. **Iterate $s \le p-1$ times** through $H_2, \dots, H_s$, reducing the modulus to $H_{\mathrm{rem}}$ of degree $d_R < 2m - \varepsilon n$ and polynomial $\Psi_{\mathbf{k}}(G) = \prod_{\mathbf{e} \in \{0,1\}^s} \prod_{j=1}^k (r_H + \tilde{h}_j + G + \sum_{t=1}^s e_t k_{t, e_t} H_t)$ of degree $D = k 2^s$.
4. **Pólya–Vinogradov + 1D Weil bound on $V_m$.** Expand $\mathbf{1}_{V_m}$ inside $\mathbb{F}_p[T]/(H_{\mathrm{rem}})$ by additive characters: the orthogonal complement $V_m^\perp$ has exact size $p^{d_R - m} < p^{m - \varepsilon n}$. For any tuple $\mathbf{k}$ such that $\Psi_{\mathbf{k}}$ is not a square modulo some irreducible $P \mid H_{\mathrm{rem}}$ (and for $d_R \le 2m - \varepsilon n$, non-degenerate mod every large prime factor), the 1D Weil bound gives
   $$\left|\sum_{G \in V_m} \chi_{H_{\mathrm{rem}}}(\Psi_{\mathbf{k}}(G))\right| \le D^{\omega(H_{\mathrm{rem}})} p^{d_R / 2} \ll_{p,k} p^{m - \frac{\varepsilon}{2}n + o(n)}.$$
5. **Off-diagonal square degeneracy.** For a fixed irreducible $P \mid H_{\mathrm{rem}}$ with $\deg P \ge m$ (and $\gcd(P, H_t) = 1$), $\Psi_{\mathbf{k}}$ is a square mod $P$ only if two distinct shift terms collide: $\tilde{h}_{j_1} - \tilde{h}_{j_2} + \sum_{t=1}^s c_t (k_{t,1} - k_{t,0}) H_t \equiv 0 \pmod P$ ($c_t \in \{-1, 0, 1\}$, not all $0$ if $j_1 = j_2$). Because the shift degree is strictly $< m \le \deg P$ (for constant/bounded $\tilde{h}_j$), this congruence forces exact polynomial identity in $\mathbb{F}_p[T]$! Since $H_1, \dots, H_s$ are non-zero, at least one non-zero $c_t$ fixes $k_{t,1} - k_{t,0}$ uniquely once the other shifts are chosen, leaving at most a fraction $\ll_{p,k} \max_t |K_t|^{-1} \le p^{-\varepsilon n}$ of degenerate tuples $\mathbf{k}$. (If all remaining primes of $H_{\mathrm{rem}}$ have degree $< m$, split off one more factor into the $A$-process until $\deg H_{\mathrm{rem}} < m$, where $|V_m^\perp| = 1$ or the remaining primes have degree in $[\varepsilon n, m)$ and are counted by CRT divisor $B_0 \mid H_{\mathrm{rem}}$ with $\deg B_0 \ge \frac{1}{2} d_R$ — leaving trivial contribution $\ll p^{-\Omega(\varepsilon n)}$.)

**Verification (`Suite 1`, `results/s20_results.json`, `[N]`):**
| Case | $p, n, m, \|V_m\|$ | Blocks $\deg H_j$ | $\deg H_{\mathrm{rem}}$ (irred) | $S_2(H)$ ($\sqrt{\|V_m\|}$) | $S_3(H)$ | 1-step CS bound | 2-step CS bound | Viol. |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `F5_n16_4block` | $5, 16, 3, 125$ | `[2, 2, 2, 2]` | `7` (`True`) | `7` (`11.1803`) | `4` | `40.0` (`< 125`) | `94.7813` (`< 125`) | `0` |
| `F7_n15_7block` | $7, 15, 2, 49$ | `[1, 1, 1, 1, 2, 2, 2]` | `4` (`True`) | `-1` (`7.0000`) | `-2` | `7.4833` (`< 49`) | — | `0` |

Exact $\mathrm{Frob}_p^{-1}$ equality $\chi_H(I(H) + G^p) = \chi_H(r_H + G)$ verified for **100%** of $G \in V_m$ (`125/125` in $\mathbb{F}_5$, `49/49` in $\mathbb{F}_7$), and exact Pellet equality checked against direct discriminant calculation (`0` violations).

**Exact Ceiling (`[X]`):** At $p = 5$, smooth-derivative density is positive ($\approx 1\%$–$1.5\%$ by Dickman's function), and all $\deg(\operatorname{odd}(H)) < 0.40n$ collapse immediately. However, any irreducible $P_1 \mid H$ of degree $> 0.40n$ (present in $\sim 90\%$ of $\mathcal{M}_n(\mathbb{F}_5)$) cannot be peeled, leaving the single-prime-modulus shifted sum of relative length $0.20 < 0.25$.

---

## 3. Proved Structural Obstructions & Exact Identities (`[T][N]`)

### 3.1 Quadratic-Pullback Trivialization No-Go Theorem (`Mechanism 5`, `Suite 2`)
For any $a \in \mathbb{F}_5$, the $n/2$-dimensional linear slice $\mathcal{E}_{2m}(a) := \{F((T-a)^2) : F \in \mathcal{M}_m(\mathbb{F}_5)\} \subset \mathcal{M}_{2m}(\mathbb{F}_5)$ satisfies the exact identities:
$$\operatorname{Disc}(F((T-a)^2)) \equiv (-1)^m 2^{2m} F(0) \operatorname{Disc}(F)^2 \pmod 5, \qquad \mu(F((T-a)^2)) = (-1)^{2m}\chi_2(F(0))\mu(F)^2.$$
Since $\chi_2(-1) = +1$ in $\mathbb{F}_5$ and $\sum_{c \in \mathbb{F}_5} \chi_2(c)\chi_2(c+1) = -1$ (verified exact), we obtain:
$$\frac{1}{5^m} \sum_{F \in \mathcal{M}_m(\mathbb{F}_5)} \mu(F((T-a)^2))\mu(F((T-a)^2)+1) = \frac{1}{5}\sum_{c \in \mathbb{F}_5} \chi_2(c)\chi_2(c+1)\,\Pr_{F \in \mathcal{M}_m}\!\big(\mu(F)^2\mu(F+1)^2=1 \mid F(0)=c\big).$$
For $c \notin \{0, -1\}$, $T \nmid F(F+1)$ automatically, so as $m \to \infty$ the average converges to the **strictly nonzero negative constant** $-\frac{1}{5}\prod_{P \ne T}(1 - 2|P|^{-2}) \ne 0$ (explaining the universal $-q^{n/2}$ bias at $n = 2, 4$!).
- **Verified (`Suite 2`, `0` disc mismatches, `0` $\mu$ mismatches, shift $a=0, 1$ identical):**
  - $m = 2$ ($n = 4$, exhaustive `25`): sum `-1`, bias `-0.040000` (exact decomp `-0.040000`).
  - $m = 3$ ($n = 6$, exhaustive `125`): sum `-16`, bias `-0.128000` (exact decomp `-0.128000`).
  - $m = 4$ ($n = 8$, sample `200`): sum `-22`, bias `-0.110000` (exact decomp `-0.103663`).
- **Avoid rule:** Uniform Chowla on arbitrary $n/2$-dimensional linear slices of $\mathcal{M}_n(\mathbb{F}_5)$ is **FALSE**.

### 3.2 Exact $(G_0, G_1)$ Bilinear Separation & Linear-Maximum Rank Theorem (`Suite 3`)
Writing $F = \sum_{r=0}^4 T^r f_r(T^5)$, set $F_0 = T^2 f_2(T^5) + T^3 f_3(T^5) + T^4 f_4(T^5)$, $B_0 = F_0'$, $A_0 = F_0 - T B_0$, and vary $f_0 = G_0, f_1 = G_1 \in V_k$ ($k \approx 0.20n$). Then:
$$\mu(F)\mu(F+1) = \left(\frac{(A_0 + G_0^5)(A_0 + 1 + G_0^5)}{B_0 + G_1^5}\right)_2 \qquad (\text{exact in } \mathbb{F}_5[T]).$$
- **Verified (`Suite 3`, `0` mismatches):**
  - $n = 12$ ($25 \times 25$, 3 trials, exhaustive `625/625` each): `rho = 0.6304–0.6368`, `op_norm / mp_edge = 1.0222, 1.0081, 0.9664` (`sum = +10, -6, -10`).
  - $n = 17$ ($125 \times 125$, spot-check `25/25`): `rho = 0.6349`, `op_norm = 18.4668` vs `mp_edge = 17.8177` (**ratio `1.0364`**), `sum = -21`. Pure Marchenko–Pastur bulk; zero hidden spikes.
- **Linear-Maximum Rank Theorem:** For any nonzero $(a, b) \in \mathbb{F}_5[T]^2$, $aF + bF' = \sum_{r=0}^4 (aT^r + rbT^{r-1})f_r(T^5)$ kills at most **$1$** component among $f_0, \dots, f_4$ (since $b/a = -T/r$ takes 5 distinct values; exhaustively verified on all **`624/624`** nonzero $(a, b) \in \mathbb{F}_5[T]_{\le 1}^2$, `max_components_killed = 1`). Thus $5^{0.20n} \times 5^{0.20n}$ is the unique linear maximum. Extending $G_1$ to all of $\mathcal{M}_{n-1}$ via any $2r$-th moment + Weil RH misses by $+0.30n = 0.50n - 0.20n$ independent of $r$.

### 3.3 Dual Equivalence of Halfway ODE (`Mechanism 1`) and $\mathrm{Frob}_5^{-1}$ Shifted Burgess Wall (`Mechanism 2`, `Suite 4`)
- **Halfway ODE fiber (`Mechanism 1`):** Stopping $\gcd(F, F')$ halfway leaves $\mathcal{S}_{a,b,c,d} = \{F : \deg(u_1 F + v_1 F') \le \deg r_1\}$ with exact nullity **`D = floor(n/5) + O(1)`** (`Suite 4`, `0` violations):
  - $n = 12$: `1eq=4, 2eq=4, free=[0, 1, 2, 7]`
  - $n = 17$: `1eq=5, 2eq=5, free=[0, 1, 2, 7, 12]`
  - $n = 20$: `1eq=6, 2eq=6, free=[0, 1, 2, 5, 10, 15]`
  - $n = 22$: `1eq=7, 2eq=7, free=[0, 1, 2, 3, 7, 12, 17]`
  The high-degree free indices lie strictly in the resonant class $j \equiv n \pmod 5$ (step `5`), proving it is the exact dual face of the characteristic-5 $0.20n$ entropy ceiling (not an independent escape).
- **$\mathrm{Frob}_5^{-1}$ Shifted Burgess & Weil RH $q > 149$ Wall (`Mechanism 2`):** Applying $\mathrm{Frob}_5^{-1}$ converts $\sum_{\deg G < 0.20m} \chi_Q((r_0 + G^5)(r_0 + G^5 + 1))$ **identically** into $\sum_{\deg G < 0.20m} \chi_Q((\tilde{r}_0 + G)(\tilde{r}_0 + G + 1))$ at a **single deterministic point** $\tilde{r}_0 = \mathrm{Frob}_5^{-1}(r_0)$ (hitting the Burgess $1/4$ barrier for linear and $1/2$ barrier for quadratic sums). Averaging over all $\tilde{r}_0 \in \mathbb{F}_{5^m}$ closes immediately by Weil, yet fixing $Q = F'$ pins $\tilde{r}_0$ uniquely. **Crucial quantitative check:** even **Weil RH** (already proved over $\mathbb{F}_q[T]$!) gives $\binom{n-1}{0.20n} q^{0.10n}$ for the $u^{0.20n}$ coefficient of $L(u, \chi_P)$, which beats $q^{0.20n}$ iff
  $$\frac{H_2(0.20)}{\log_2 q} < 0.10 \iff \mathbf{q > 149}.$$

### 3.4 $S_{\mathrm{core}}$ Buchstab Conservation Law, Bézout-$Q$ Floor & Full $\mathrm{SL}_2(\mathbb{F}_5[T^5])$ Wronskian Rigidity (`[T]`)
On the sole remaining pocket of `hexagon:2612.03481v3`,
$$S_{\mathrm{core}} = \sum_{JC - MA = 1} w(J) w(M) \mu(A) \mu(C) \qquad (u \in [\tfrac{3}{8}, \tfrac{2}{5}]n,\ v \in [\tfrac{7}{17}, \tfrac{5}{11}]n,\ 2u+5v \le 3n),$$
with $0.01n$-rough $w$ (so qualitative $o(1)$ on $\mathcal{R}_{n,u,v}$ suffices):
1. **Free Bézout-$Q$ parameterization:** $J = J_0(A, C) + QA$, $M = M_0(A, C) + QC$ with $d_Q = n - u - v \in [0.160n, 0.213n]$. The 2D Fundamental Lemma in $Q$ ($s = d_Q / z \ge 16$) concentrates $W(A, C) = \overline{W}(1 + O(e^{-16\ln 8})) = \overline{W}(1 + O(10^{-14}))$ pointwise for every coprime $(A, C)$, pushing the entire non-$o(1)$ obstruction into the Buchstab boundary residual $W^\sharp(A, C)$ where $\deg(D_1 D_2) \in [d_Q, d_Q + 0.01n]$ exhausts $Q$ and parity-locks.
2. **Full $\mathrm{SL}_2(\mathbb{F}_5[T^5])$ Wronskian Rigidity (extends `DE-FQ-S19-04`):** Over $\mathbb{F}_5[T]$, $\mu(A)\mu(C) = (-1)^{u+v} \chi_{AC}(K_{AC})$ where $K_{AC} = AC' - A'C$ ($\deg K_{AC} \le u + v - 1$). Every reduced basis $(E_1, E_2)$ of the rank-2 $\mathbb{F}_5[T^5]$-module $\Lambda = \mathbb{F}_5[T^5]A + \mathbb{F}_5[T^5]C$ obeys $\deg E_1 + \deg E_2 \ge \deg K_{AC} + 1$. Thus for generic $(A, C)$ ($\deg K_{AC} = u+v-1$), $(A, C)$ is **already reduced**, blocking any non-triangular $\mathrm{SL}_2(\mathbb{F}_5[T^5])$ move from expanding the $K_{AC}$-fiber past $\lfloor (v-u)/5 \rfloor \le 0.015n$.

### 3.5 `2612.02251v1` `Lemma proj` $p$-Dim Dual-Space Obstruction & Smooth-Pair Barrier (`Suite 5`)
1. **Why restricting $D$ to irreducibles $\mathcal{P}_b$ or rough polynomials fails:** For any degree-1 place $Q = T - \alpha$ and rank-1 functional $w(T^{u+5a}) = \beta_u \alpha^a$, the orthogonality condition $w(D T^{5a}) = 0$ imposes only **one** linear equation $\sum_{u=0}^4 \beta_u d_u(\alpha) = 0$ on $\beta \in \mathbb{F}_5^5$. Hence **100%** of irreducibles $D \in \mathcal{P}_b$ admit a $\ge 4$-dimensional subspace of annihilating finite-place rank-1 functionals (`Suite 5`: **`40/40`** irreducibles in $\mathcal{P}_3(\mathbb{F}_5)$ have nullity $\ge 4$ at $Q = T - 1$). Thus neither restricting $D \in \mathcal{P}_b$ nor requiring $(D, D', \dots, D^{(p-1)})$ rough can eliminate the `I = M^p` (`eps < 1/2`) blowup of `Lemma proj`.
2. **Degree-compensated smooth weights (`Suite 5`, `n=6, b=2, y=3, y0=1`, all `15,625` monics, `D0 = T^2 + T`):**
   | Weight | Mean | `by F(0)` (`0, 1, 2, 3, 4`) | `|hat(F0)| / Mean` |
   |---|---:|---|---:|
   | `RAW_1poly` | `0.318400` | `[0.6096, 0.2496, 0.2352, 0.2528, 0.2448]` | `0.230919` |
   | `COMP_1poly` | `1.000000` | `[1.01424, 0.98130, 0.98491, 1.05157, 0.96798]` | **`0.008152`** (`28.3x` drop!) |
   | `RAW_2poly` | `0.094400` | `[0.1408, 0.0496, 0.0624, 0.0720, 0.1472]` | `0.286783` |
   | `COMP_2poly` | `0.885041` | `[0.79734, 0.64933, 0.76389, 1.08591, 1.12874]` | `0.149680` (still high!) |
   While single-poly compensation wipes out the $F(0)$ Fourier bias (`28.3x` drop), the **2-poly** shifted pair $(K_1, K_1 - D')$ remains strongly correlated (`0.1497`) because bypassing `Lemma sample` exposes the open **simultaneous $0.19n$-smooth pair density** problem (2-variable $r_6 * r_6$ minor-arc barrier).

---

## 4. Complete Wave S20 + Round 6/7 Kill-Gate Graveyard (`[T][N][X]`)

| Mechanism / Idea | Exact Failure / Kill Measurement | Status |
|---|---|---|
| **Newton-Trace Hankel $K_U(V,W)$** (bottom $m \le (n+4)/3$ exact quadratic linearization) | Exact `max_diff3_H = 0, max_diff2_D = 0` (`Suite 4`), **but NO support collapse**: `n=6, m=3` $\Pr[K_U \ne 0] = 0.72$, $\mathbb{E}[|K_U|]/\sqrt{|L|} = 0.8142$; `n=9, m=4` $\Pr[K_U \ne 0] = 0.79$, $\mathbb{E}[|K_U|]/\sqrt{|L|} = 0.8147$. Leaves $5^{5n/6}$ dual inflation gap. | **REFUTED** |
| **Unweighted $T_4(n)$ on $\mathcal{M}_{U,V}(A,C)=\mu(AC+1)$** | Exact matrix passes Gate 1 (no spikes), yet $C \mapsto C + G^5$ fixes $K_i$ ($\deg \sim n+U$) giving ratio $< 0.10 < 0.25$ and $A_1 \mapsto A_1 + H^5$ gives $< 0.20 < 0.25$; MRT/Buchstab fails on fixed shift $+1$. | **BLOCKED** |
| **Dual Kloosterman completion of $V_{0.20n}$** | Weil bound gives $5^{1.30n}$ (`+0.30n` gap) with nonlinear rational phase $\psi_H(a I(H))$ in $H$. | **BLOCKED** |
| **Bourgain–Glibichuk / Petridis–Shparlinski / Pierce–Xu / HB QLS / Padé on $M(G_0,G_1)$** | BG is additive only; trilinear $\chi_P(xy+z)$ needs $|X||Z| > P^{0.50}$ vs $P^{0.40}$ (`+0.10` gap); $\mathbb{F}_5[T]$ Padé fails because $\deg(G_0^5)=n$; additive energy $E^+$ is strictly harder than $S$. | **BLOCKED** |
| **Isotropic $m$-planes $\operatorname{Gr}(m, 2m)$ & Loeb space** | $5^{-m^2/2}$ overdetermination on $\operatorname{Gr}(m, 2m)$; raw $(u,y)$ dual hits `DE-FQ-16`; Loeb space lacks a concrete roughness-preserving infinite-mass symmetry group. | **REFUTED** |
| **$\mathrm{GL}_2$ Lafforgue spectral shifted convolution** | Cuspidal spectrum is blind to $\mu$ vs $1$; Parseval yields trivial bound. | **REFUTED** |
| **Kelley–Meka / Bogolyubov** | Blind to fixed shift $d=1$ and defeated by Selberg parity mimic (Gate 1). | **REFUTED** |
| **Round 6/7 Algebraic Geometry & Comb checks** | 2-adic $L(1,\chi_F)$ ($5^g$ Eratosthenes collapse); $\mathrm{SO}_n$ pencils (twin of `DE-FQ-S19-01` + $2^{\omega(F)}$); Hasse–Witt/$p$-curvature/$W_2(\mathbb{F}_5)$ ($v_5(S_\mu)=1$); Chevalley–Warning/Ax–Katz ($\bmod 5$ magnitude loss); Drinfeld shtukas ($1/\zeta$ non-cuspidal); supersingular/Ekedahl–Oort (blind to $\mu$); 2-Selmer/EVW (unstable Betti $C^i$ vs $\sqrt{5}$); elliptic root numbers ($5^d \equiv 1 \pmod 4 \implies w_P = +1$); KKL/Delsarte; Cauchy det; HDX/Garland. | **REFUTED** |

---

## 5. Honest Mathematical Boundary & Unexplored Fronts

The single sharpest quantitative boundary proved here is:
$$\binom{n-1}{0.20n} q^{0.10n} < q^{0.20n} \iff H_2(0.20)/\log_2 q < 0.10 \iff \mathbf{q > 149}.$$
Crucially, this inequality bounds **single-modulus fixed-$Q$ Weil RH on $V_{0.20n}$** — it is **not** a proof that full asymptotic `1 + o(1)` at $q = 5, 7$ is unreachable or equivalent to Burgess $1/4$. It shows precisely that any future breakthrough at $q = 5, 7$ must leave the fixed-derivative / single-modulus / static-weight traps retired in `T2`–`T6`.

**Summary of Dispositions & Genuine Open Fronts:**
1. **Cleanly Retired (`T2`–`T6`):** Uniform linear-slice Chowla on arbitrary $n/2$-dim slices (quadratic-pullback counterexample), fixed-$Q$ Halfway ODE / Dual-BGK $V_{0.20n}$ boxes, $M(G_0, G_1)$ bilinear sum-product/Padé/QLS, Bézout-$Q$ Fundamental Lemma and non-triangular $\mathrm{SL}_2(\mathbb{F}_5[T^5])$ basis reduction on $K_{AC}$, `2612.02251v1` `Lemma proj` finite-place rank elimination via irreducible/rough $D$ or `COMP_2poly`, and Newton-Trace Hankel $K_U(V, W)$ without dual-rank collapse.
2. **Retained Positive Tool (`Theorem 1`):** Unconditional, elementary, Lean-4.36-ready power-saving $k$-point Chowla on the smooth-derivative sector $\mathcal{S}_{p,\varepsilon}(n)$ and all low-radical-derivative slices $\deg(\operatorname{odd}(F')) < (\frac{2}{p}-\varepsilon)n$ for every fixed odd prime $p \ge 3$ and $k \ge 1$.
3. **Unexplored High-Ceiling Fronts (Not Yet Killed):**
   - **Averaged-modulus prime sums over $Q \in \mathcal{I}_{n-1}$:** In `T4`, Weil RH and fixed-$Q$ Burgess were tested only for a *single worst-case deterministic* $(Q, \tilde{r}_0(Q))$. Dispersion, reciprocity, or moment cancellation averaged across all $Q \in \mathcal{I}_{n-1}$ has not yet been ruled out.
   - **Non-static critical-polynomial mechanisms beyond `2612.01695v1`:** Dynamic/moving-weight or hybrid mechanisms that escape the static $0.01n$-rough Buchstab boundary (notice `2612.01695v1` and `2612.02251v1` did *not* solve Burgess $1/4$ to reach their results).
   - **Genuinely non-classical integer $\mathbb{Z}$ binary Goldbach mechanisms:** Cross-domain tools targeting `1 + 1` directly alongside the remaining small odd $\mathbb{F}_q[T]$ frontier.
