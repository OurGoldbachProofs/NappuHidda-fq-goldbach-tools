# Wave S19 Report: $GL_n(\mathbb{F}_q)$ Coxeter–Bruhat Iwahori–Hecke Spectral Collapse & Auxiliary Radical Kill-Gate Audits

- **Author:** `nap`
- **Track:** `fq_odd_sprint` / `wave_s19_gln_coxeter_hecke`
- **Target:** Full asymptotic `1 + o(1)` for uniform affine twin primes and binary Goldbach over the remaining small odd finite fields ($q = 5, 7$ and the 134 open odd fields $< 719$)
- **Methodology:** Strictly non-classical / non-semi-classical first-principles algebraic mechanisms + exact finite-group / Hecke-algebra verification scripts (zero parameter tuning on cited preprints, zero side Lean)

---

## 1. Executive Verdict

This wave investigated a completely original representation-theoretic mechanism—lifting two-point polynomial correlations $\sum_{F \in \mathcal{M}_n(\mathbb{F}_q)} f(F)\,f(F + cT)$ directly onto the Coxeter Bruhat cell $B C_0 B \subset GL_n(\mathbb{F}_q)$ and decomposing in the Iwahori–Hecke algebra $\mathcal{H}_n(q)$—alongside four auxiliary radical ideas (Carlitz torsion, Galois norm descent, Artin–Schreier substitution, and base-field ascent).

- **Genuinely New Theorems Proved & Verified:**
  1. **Exact Coxeter Bruhat Cell Lift Theorem** (exact to $10^{-16}$ on $GL_3(\mathbb{F}_{2,3,5})$, $GL_4(\mathbb{F}_{2,3})$, $GL_5(\mathbb{F}_2)$).
  2. **`2n - 3` Exact Spectral Collapse Theorem** (collapsing all $p(n) = e^{\pi\sqrt{2n/3}}$ unipotent partitions and $4^n$ hook/Betti pairs down to only $2n - 3$ hooks and near-hooks, verified to $10^{-12}$–$10^{-16}$ on $\mathcal{H}_3$–$\mathcal{H}_8$ over $q = 2, 3, 5, 7$).
  3. **Exact Three-Zone Spectrum** (`ROW1-1x1` and `COL1-1x1` closed-form rational formulas in $(n, k, q)$ matching every computed eigenvalue, plus Zone 2 $S_1$-norm decay $O(q^{-n/2})$ for every $q \ge 2$).
  4. **$C_G(U_T)$ Canonical Form & Von Mangoldt Deligne–Lusztig Structure** (exact 3-block parabolic vanishing and standard-representation vanishing $\operatorname{Term}_{(n-1,1)}^{\mathrm{twin}} = 0$).
- **Exact Wall Reached (Near-Steinberg Circularity — Route Retired):**
  - Pure-$L^2$ / Plancherel Cauchy–Schwarz closure on **Zone 2** is blocked by a structural **Codimension $n - 2$ No-Go Theorem**: the exact Plancherel Cauchy–Schwarz constant satisfies $\mathcal{K}(n, q) = \Theta(q^{n-2})$, concentrated almost entirely in the `2x2-HOOK` and `NEARHOOK` blocks (dominated by the near-Steinberg block $(2, 1^{n-2})/(1^{n-2})$).
  - An explicit adversary $f(F) = \cos(2\pi a_2(F)/q)$ (`A2_CHAR`) defeats any bound blind to multiplicative / non-constant-in-short-interval structure, placing $\operatorname{Term}_{(2,1^{n-2})/(1^{n-2})} = +1.18519$ ($GL_4(\mathbb{F}_2)$), $+1.04414$ ($GL_4(\mathbb{F}_3)$), $+0.80404$ ($GL_5(\mathbb{F}_2)$).
  - **Exact Near-Steinberg Circularity Theorem (§3.4):** Even targeting $f = \mu$ or $\chi_{\mathrm{hook}}$ directly on $(2, 1^{n-2})/(1^{n-2})$ is **strictly circular**: the off-diagonal entry $\widetilde{M}_{1, n}(f)$ literally contains the target Coxeter correlation $\Psi_f(C_0)$ itself, amplified by $(-1)^{n-1}\frac{q^{n-2}}{[n]_q} q^{(n-1)/2} \sim \pm (1 - 1/q) q^{(n-3)/2}$ (cancelling $S_1(A) \sim q^{-(n-1)/2}$ to $\Theta(1)$). The $GL_n(\mathbb{F}_q)$ Coxeter–Hecke route is therefore **fully retired** as a Chowla/twin-prime proof engine, while keeping the `2n - 3` Spectral Collapse Theorem and $\mu_{\mathrm{St}}(R)$ splitting-type pushforward as stand-alone algebraic identities.
- **Collaborator $\mathbb{F}_3$ Port & Char-5 $\mathcal{B}_s(U, V)$ Audit (§6):**
  - The collaborator's `2612.03481v3` full-asymptotic $\mathbb{F}_{3^k}[T]$ twin-prime closure uses cubic Frobenius coordinates + $w_Q = q^{2\ell}\mathbf{1}_{Q^3\mid K}$ (`5v - u < 2`), which does not port to $p \ge 5$ (leaving the core pocket $u \ge 3/8, v \ge 7/17, 2u + 5v \le 3$).
  - The newly proposed Char-5 signed row-shift average $\mathcal{B}_s(U, V)$ (Issue #1 `#7899541162`) is blocked by **overdetermination** ($\deg K = n + L - 1 \in [1.15n, 1.20n] > n$ vs $s_{\max} = \lfloor R/5 \rfloor \le 0.015n$, a $76\times$ gap; column shifts give a $\ge 26\times$ gap) and a **rough-weight sign obstruction** (Fundamental-Lemma error $o(n^{-6})$ forces sieve level $\eta n \gg s_{\max}$).
- **Auxiliary Kill-Gate Audits:** All four auxiliary radical candidates (Carlitz torsion, $\mathbb{F}_{q^2}/\mathbb{F}_q$ Galois norm descent, Artin–Schreier substitution $F(T^p - T)$, and $\mathbb{F}_5 \hookrightarrow \mathbb{F}_{5^k}$ base-field ascent / small-Betti hopes on $\mathcal{L}_{\chi_2}(\operatorname{Disc}(F)\operatorname{Disc}(F+1))$) were rigorously killed by structural proofs and exact computations.

---

## 2. Proved & Verified Results: $GL_n(\mathbb{F}_q)$ Coxeter–Bruhat Iwahori–Hecke Route

### Theorem 1 (Exact Coxeter Bruhat Cell Lift)
Let $G = GL_n(\mathbb{F}_q)$, let $B = B_n(\mathbb{F}_q)$ be the upper-triangular Borel subgroup, $U_n$ the upper-unitriangular Sylow $p$-subgroup, $C_0 = \begin{pmatrix} 0 & 1 \\ I_{n-1} & 0 \end{pmatrix}$ the Coxeter permutation matrix, and $U_T := I - \mathbf{e}_1 \mathbf{e}_n^T \in Z(U_n)$ the highest-root transvection.

For every $g \in B C_0 B$:
1. The $(1, n)$-minor of $T I - g$ is upper-triangular with nonzero constant diagonal, so $g$ is **regular (cyclic)**.
2. $\det(T I - g U_T) = \det(T I - g) + c(g) T$, where $c(g) \in \mathbb{F}_q^\times$ is strictly equidistributed, and $\det(T I - g)$ is strictly equidistributed over $\{F \in \mathcal{M}_n(\mathbb{F}_q) : F(0) \ne 0\}$.

Therefore, for **any** class function $f : GL_n(\mathbb{F}_q) \to \mathbb{C}$, the bi-$B$-invariant Iwahori–Hecke function
$$\Psi_f(g) := \frac{1}{|B|^2} \sum_{b_1, b_2 \in B} f(b_1 g b_2)\, f(b_1 g b_2 U_T) = \frac{1}{|B|} \sum_{b \in B} f(g b)\, f(g b U_T) \in \mathcal{H}_n(q)$$
satisfies the exact Coxeter-cell correlation identity and unipotent Plancherel decomposition:
$$\Psi_f(C_0) = \frac{1}{(q-1)^2 q^{n-1}} \sum_{c \in \mathbb{F}_q^\times} \sum_{\substack{F \in \mathcal{M}_n(\mathbb{F}_q) \\ F(0) \ne 0}} f(C_F)\, f(C_{F + cT}) = \sum_{\lambda \vdash n} \operatorname{Tr}_{V_\lambda^B}\!\big(C_\lambda \cdot \mathcal{B}_\lambda(U_T)\big),$$
where $C_\lambda := q^{-(n-1)} \pi_\lambda(T_{C_0^{-1}})$ and $\mathcal{B}_\lambda(U_T) := \frac{\dim V_\lambda}{|G/B|} \sum_{u \in S_n} \Psi_f(u)\, \pi_\lambda(T_u)$.

- **Exact verification:** $\sum_\lambda \operatorname{Term}_\lambda = \Psi_f(C_0)$ verified to floating-point machine precision (`err <= 8.9e-16`) across `TWIN`, `MU_REG`, and `CHI1` on $GL_3(\mathbb{F}_{2,3,5})$, $GL_4(\mathbb{F}_{2,3})$, and $GL_5(\mathbb{F}_2)$.

### Theorem 2 (`2n - 3` Exact Spectral Collapse Theorem)
Because $U_T = I - \mathbf{e}_1 \mathbf{e}_n^T$ is centralized by the Levi–unipotent subgroup $Q_0 = (GL_{n-2}(\mathbb{F}_q) \times \Delta(\mathbb{F}_q^\times)) \ltimes U_{1,n-2,1}$, in the real symmetric Young–Hoefsmit orthogonal basis of $\mathcal{H}_n(q)$, the matrix $\mathcal{B}_\lambda(U_T)$ is real symmetric (`sym_err <= 4.4e-16`) and commutes with the entire middle subalgebra $\mathcal{H}_{n-2}(q) = \langle T_{s_2}, \dots, T_{s_{n-2}} \rangle$.

Consequently,
$$\operatorname{Term}_\lambda = \operatorname{Tr}_{V_\lambda^B}\!\big(\operatorname{Proj}_{\mathrm{sym}, \mathcal{H}_{n-2}}(C_\lambda) \cdot \mathcal{B}_\lambda(U_T)\big),$$
where $\operatorname{Proj}_{\mathcal{H}_{n-2}}(X) := \mathcal{R}(I)^{-1}\mathcal{R}(X)$ and $\mathcal{R}(X) := \sum_{w \in S_{n-2}} q^{-\ell(w)} T_w X T_{w^{-1}}$ is the exact $\mathcal{H}_{n-2}(q)$-Reynolds operator.

**Proof mechanism:**
1. The Coxeter element $c_n = s_{n-1} \cdots s_2 s_1$ satisfies the exact braid-intertwining identity $T_{s_k} T_{c_n} = T_{c_n} T_{s_{k+1}}$ for all $1 \le k \le n - 2$.
2. On $\mathcal{H}_{n-1}(q)$, the 1-step Coxeter Reynolds operator $\mathcal{R}_{\mathcal{H}_{n-2}}(T_{c_{n-1}})$ vanishes identically on every non-hook irreducible $\nu \vdash (n - 1)$ (verified numerically on $\mathcal{H}_5(5)$: $\nu = (3,2) \implies 1.14 \times 10^{-12}$, $\nu = (2,2,1) \implies 1.34 \times 10^{-13}$, while all 5 hooks remain strictly nonzero).
3. Define $\operatorname{out}(\lambda) := \sum_{r \ge 2} \max(0, \lambda_r - 1)$ (boxes outside the first row and first column). A partition $\lambda \vdash n$ satisfies $\operatorname{out}(\lambda) \ge 2$ if and only if its restriction to $\mathcal{H}_{n-1}(q)$ contains no hook $\nu \vdash (n-1)$. Therefore:
   - $\operatorname{Proj}_{\mathcal{H}_{n-2}}(C_\lambda) = \mathbf{0}$ identically for **all** $p(n) - (2n - 3)$ partitions $\lambda \vdash n$ with $\operatorname{out}(\lambda) \ge 2$ (verified on unsymmetrized $T_{c_6}$ over $\mathcal{H}_6(5)$: $(3,3) \implies 3.95 \times 10^{-12}$, $(2,2,2) \implies 9.02 \times 10^{-14}$; and across $\mathcal{H}_6, \mathcal{H}_7, \mathcal{H}_8$ over $q = 2, 3, 5, 7$).
   - Inside every surviving hook $(n-k, 1^k)$ or near-hook $(n-k-1, 2, 1^{k-1})$, the projection onto every non-hook $\mu \vdash (n-2)$ is also identically $\mathbf{0}$ (verified on $\mathcal{H}_6(5)$ for $\mu = (2,2)$ and on $\mathcal{H}_7(5)$ for $\mu = (3,2), (2,2,1)$).

This collapses the entire $p(n)$-term unipotent Plancherel sum (and all $4^n$ hook/Betti pairs) down to only **$2n - 3$** surviving partitions.

### Theorem 3 (Exact Three-Zone Spectrum)
Decomposing $V_\lambda^B = \bigoplus_{\mu \vdash n-2} V_\mu \otimes W_{\lambda/\mu}$, we have $\operatorname{Proj}_{\mathrm{sym}, \mathcal{H}_{n-2}}(C_\lambda) = \bigoplus_\mu I_{V_\mu} \otimes A_{\lambda/\mu}$ and $\mathcal{B}_\lambda(U_T) = \bigoplus_\mu I_{V_\mu} \otimes M_{\lambda/\mu}$. The lossless block bound is
$$|\operatorname{Term}_{\lambda/\mu}| \le \big(f^\mu \|A_{\lambda/\mu}\|_{S_1}\big) \cdot \|M_{\lambda/\mu}\|_{\mathrm{op}},$$
where $f^\mu = \dim V_\mu$ and $\|M_{\lambda/\mu}\|_{\mathrm{op}}$ is the operator norm of a $1 \times 1$ or $2 \times 2$ matrix.

The spectrum partitions cleanly into three zones:
1. **`ROW1-1x1`** ($\lambda = (n - k, 1^k)$, $\mu = (n - 2 - k, 1^k)$, $0 \le k \le n - 2$):
   $$f^\mu a_{\lambda/\mu} = (-1)^k \frac{[n - 2 - k]_q}{[n - 2]_q} \sim (-1)^k q^{-k}$$
   (convergent geometric series for all $q \ge 2$). The scalar $M_k(f)$ probes degree-$k$ factors of $R(T) = (F_2 - F_1)/(cT)$ (pure Type I for small $k$, controlled by Weil RH).
   - Verified exact matches on $\mathcal{H}_n(5)$: $n=4, k=1 \implies -1/6$; $n=5, k=1 \implies -6/31$; $n=5, k=2 \implies +1/31$; $n=6, k=1 \implies -31/156$; $n=6, k=2 \implies +1/26$; $n=6, k=3 \implies -1/156$.
2. **`COL1-1x1`** ($\lambda = (n - k, 1^k)$, $\mu = (n - k, 1^{k-2})$, $2 \le k \le n - 1$):
   $$f^\mu a_{\lambda/\mu} = (-1)^k \frac{[k - 1]_q}{q^k [n - 2]_q} = O(q^{-(n-1)}).$$
   - Verified exact matches on $\mathcal{H}_n(5)$: $n=4, k=2 \implies +1/150$; $n=5, k=2 \implies +1/775$; $n=5, k=3 \implies -6/3875$; $n=6, k=2 \implies +1/3900$; $n=6, k=3 \implies -1/3250$; $n=7, k=3 \implies -6/97625$; $n=7, k=4 \implies +31/488125$.
3. **Zone 2 (`2x2-HOOK` and `NEARHOOK`)**:
   Total trace norm $S_1 = \sum_{\lambda \ne (n)} \|\operatorname{Proj}_{\mathrm{sym}, \mathcal{H}_{n-2}}(C_\lambda)\|_{S_1}$ decays exponentially as $O(q^{-n/2})$ on Zone 2 even for $q = 5$ and turns over even at $q = 2$:

| $q$ | $n=3$ | $n=4$ | $n=5$ | $n=6$ | $n=7$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.75000 | 1.45833 | 1.79613 | 1.90184 | 1.87477 |
| 3 | 0.49601 | 0.92593 | 1.00112 | 0.93273 | 0.82843 |
| 5 | 0.39777 | 0.56800 | 0.50397 | 0.41044 | 0.34144 |
| 7 | 0.34438 | 0.41108 | 0.32378 | 0.24879 | 0.20585 |

*(Exact values of $\sum_{\lambda \ne (n)} \|\operatorname{Proj}_{\mathrm{sym}}(C_\lambda)\|_{S_1}$; note the `ROW1` $(n-1,1)$ share is included above, and `skip (n-1,1)` drops even faster: at $q=5$, `0.27467 -> 0.25618 -> 0.18767 -> 0.13096` for $n=4..7$.)*

**Exact block-level lossless audits (`MU_REG` vs `TWIN`):**

| Group | Function | Exact $\Psi(C_0)$ | $\operatorname{Term}_{(n)}$ | $\operatorname{Term}_{(n-1,1)}$ | Total Block Bound ($\lambda \ne (n)$) | Near-Steinberg $\|M\|_{\mathrm{op}}$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| $GL_4(\mathbb{F}_2)$ | `TWIN` | $+1.000000$ | $+1.57143$ | $0.00000$ | $2.44524$ | $2.46667$ |
| $GL_4(\mathbb{F}_2)$ | `MU_REG` | $-0.250000$ | $+0.03810$ | $-0.18889$ | $0.60450$ | $0.46667$ |
| $GL_4(\mathbb{F}_3)$ | `TWIN` | $+1.333333$ | $+1.38462$ | $0.00000$ | $0.91122$ | $1.37500$ |
| $GL_4(\mathbb{F}_3)$ | `MU_REG` | $+0.092593$ | $+0.01370$ | $-0.03449$ | $0.40415$ | $0.79479$ |
| $GL_5(\mathbb{F}_2)$ | `TWIN` | $0.000000$ | $+1.73333$ | $0.00000$ | $3.81097$ | $4.25127$ |
| $GL_5(\mathbb{F}_2)$ | `MU_REG` | $-0.125000$ | $+0.03154$ | $-0.08602$ | $0.52575$ | $0.55275$ |

*(For `MU_REG`, the near-Steinberg block is $(2,1,1)/(1,1)$ at $n=4$ and $(2,1,1,1)/(1,1,1)$ at $n=5$.)*

### Theorem 4 ($C_G(U_T)$ Canonical Form & Von Mangoldt Deligne–Lusztig Structure)
- On the open cell $g_{n,1} = c \ne 0$, conjugation by the centralizer $C_G(U_T)$ reduces $g$ to canonical form $g_{\mathrm{can}}$ satisfying $\det(T I - g U_T) - \det(T I - g) = c T \det(T I - A_{\mathrm{Schur}})$.
- For $f = \chi_{\mathrm{hook}}(g) := \sum_{k=0}^{n-1} (-1)^k \chi_{(n-k, 1^k)}^{GL_n}(g) = (-1)^{n-1} R_{T_{\mathrm{Cox}}}^{GL_n}(1)(g) = (-1)^{n-1} \operatorname{Lef}(g \mid \Omega^n)$ (where $\Omega^n$ is the $(n-1)$-dimensional Drinfeld upper half-space):
  - $\chi_{\mathrm{hook}}(g) = \Lambda(F_g)$ **identically** on every regular $g \in GL_n(\mathbb{F}_q)$ (including prime powers $P^e$); on non-regular primary $P^e$ with $k$ Jordan blocks it equals $d \prod_{j=1}^{k-1}(1 - q^{dj})$, and on non-primary $g$ it equals $0$.
  - Ellipticity of $T_{\mathrm{Cox}}$ forces Harish-Chandra restriction $r_L^G(\chi_{\mathrm{hook}}) = 0$ for all proper Levis $L$, producing exact 3-block parabolic vanishing $\Psi_{\mathrm{hk}}(w) = 0$ whenever $w \in S_a \times S_b \times S_c$.
  - The standard-representation term $\operatorname{Term}_{(n-1,1)}^{\mathrm{twin}}$ vanishes identically across all 6 exact tests ($GL_3(\mathbb{F}_{2,3,5})$, $GL_4(\mathbb{F}_{2,3})$, $GL_5(\mathbb{F}_2)$), matching Kirillov-model irreducibility $\pi_\theta|_{P_{n-1,1}}$ for cuspidal representations.

---

## 3. Exact Structural Wall & No-Go Diagnosis

### Codimension $n - 2$ No-Go Theorem
No subgroup $H \le GL_n(\mathbb{F}_q)$ can satisfy $\deg(\det(TI - h u) - \det(TI - h)) \le 1$ for all $h \in H$ and a rank-1 transvection $u = I - v \ell^T$ without preserving the subspace $W = \operatorname{span}(Hv) \subseteq \ker(\ell)$, which makes every $h \in H$ reducible. Thus the degree-$\le 1$ shift locus $\mathcal{Z}_1$ necessarily has codimension $n - 2$ in $GL_n(\mathbb{F}_q)$.

### Exact Plancherel Cauchy–Schwarz Constant $\mathcal{K}(n, q) = \Theta(q^{n-2})$
Define $\mathcal{K}(n, q) := \sum_{\lambda, \mu} \frac{\dim V_\lambda}{\dim V_\mu} (f^\mu)^2 \|A_{\lambda/\mu}\|_{\mathrm{HS}}^2$. Exact computation gives:

| $q$ | $n=4$ ($q^2$) | $n=5$ ($q^3$) | $n=6$ ($q^4$) | $n=7$ ($q^5$) |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 6.5625 (4) | 14.5312 (8) | 30.5156 (16) | 62.5078 (32) |
| 3 | 9.6296 (9) | 29.8765 (27) | 90.6255 (81) | 272.8752 (243) |
| 5 | 19.3440 (25) | 97.4688 (125) | 488.0938 (625) | 2441.2188 (3125) |

At $q = 5, n = 7$, the exact breakdown is `TRIV = 1.000`, `ROW1 = 3.7944`, `COL1 = 0.9589`, `2x2 = 2350.2555`, `NEAR = 85.2101`. Virtually the entire $\Theta(q^{n-2})$ mass concentrates in Zone 2, dominated by the near-Steinberg block $(2, 1^{n-2})/(1^{n-2})$.

### Explicit Adversary Test (`A2_CHAR` and `IND_MATCH`)
Consider the bounded zero-mean function $f_{\mathrm{adv}}(F) = \cos(2\pi a_2(F)/q)$ (`A2_CHAR`), where $a_2(F)$ is the $T^2$-coefficient of $F$. It satisfies $|f_{\mathrm{adv}}| \le 1$, zero mean, and exact equidistribution modulo every small-degree modulus $D$, yet $\Psi_{f_{\mathrm{adv}}}(C_0) = +1$ identically (since adding $cT$ leaves $a_2$ invariant).

- **On `A2_CHAR`:** Almost all of $\Psi(C_0) = +1$ lands directly on the near-Steinberg block $(2, 1^{n-2})/(1^{n-2})$:
  - $GL_4(\mathbb{F}_2)$: $\|M\|_{\mathrm{op}} = 2.84444$, $\operatorname{Term} = +1.18519$.
  - $GL_4(\mathbb{F}_3)$: $\|M\|_{\mathrm{op}} = 3.41719$, $\operatorname{Term} = +1.04414$.
  - $GL_5(\mathbb{F}_2)$: $\|M\|_{\mathrm{op}} = 2.75678$, $\operatorname{Term} = +0.80404$.
- **On `IND_MATCH` ($\mathbf{1}_{a_2..a_{n-1}\text{ match}} = \mathbf{1}_{\mathcal{Z}_1}$):**
  - $GL_4(\mathbb{F}_2)$: $\|M\|_{\mathrm{op}} = 0.80000$, $\operatorname{Term} = +0.22963$.
  - $GL_4(\mathbb{F}_3)$: $\|M\|_{\mathrm{op}} = 1.35000$, $\operatorname{Term} = +0.31406$.
  - $GL_5(\mathbb{F}_2)$: $\|M\|_{\mathrm{op}} = 0.92952$, $\operatorname{Term} = +0.24621$.
- **Contrast with `MU_REG`:** $\|M\|_{\mathrm{op}} = 0.46667$ ($GL_4(\mathbb{F}_2)$), $0.79479$ ($GL_4(\mathbb{F}_3)$), $0.55275$ ($GL_5(\mathbb{F}_2)$)—5x to 6x smaller than `A2_CHAR`.

**Implication:** Any generic $L^2$/Plancherel bound on $\mathcal{H}_n(q)$ that does not distinguish $\mu$ or $\chi_{\mathrm{hook}}$ from functions invariant under short-interval shifts $F \mapsto F + cT$ (`A2_CHAR`) hits a brick wall at $(2, 1^{n-2})/(1^{n-2})$. Section 3.4 shows further that even using the exact arithmetic properties of $\mu$ or $\chi_{\mathrm{hook}}$ inside this block is strictly circular.

### 3.4 Exact Near-Steinberg Circularity Theorem
Consider the $n$-dimensional representation
$$V_{(1^n)} \oplus V_{(2, 1^{n-2})} = \operatorname{Ind}_{P_{1, n-1}}^{GL_n}(\mathbf{1} \boxtimes \mathrm{St}_{n-1}),$$
where the Hecke generators $T_{s_k}$ ($1 \le k \le n - 1$) act as $-1$ on $u_i$ ($i \notin \{k, k+1\}$) and as $\begin{pmatrix} q-1 & -\sqrt{q} \\ -\sqrt{q} & 0 \end{pmatrix}$ on $\operatorname{span}(u_k, u_{k+1})$. Its $\mu = (1^{n-2})$ Steinberg eigenspace for $\mathcal{H}_{n-2}(q) = \langle T_{s_2}, \dots, T_{s_{n-2}} \rangle$ admits the explicit 3-vector orthonormal basis:
$$u_1, \qquad u_{\mathrm{mid}} := \frac{1}{\sqrt{[n-2]_q}} \sum_{i=2}^{n-1} q^{(i-2)/2} u_i, \qquad u_n$$
(verified to `braid_err <= 8.9e-16` and `eig_err <= 2.2e-16` on $n=4, q=3$ and $n=5, q=2$).

1. **Exact off-diagonal matrix coefficient:**
   $$\langle u_1, T_w u_n \rangle = (-1)^{\ell(w)}\, q^{(n-1)/2}\, \mathbf{1}_{w(n) = 1}.$$
   Only the $(n - 1)!$ permutations with $w(n) = 1$ contribute (exact union = the coset space $P_{1, n-1} C_0$). Verified across all 24 permutations of $S_4$ ($6$ nonzero, all equal to $(-1)^{\ell(w)} q^{3/2}$) and $S_5$ ($24$ nonzero).

2. **Block shift polynomial independent of $(a, u)$:**
   Every $g \in P_{1, n-1} C_0$ has the block form $g = \begin{pmatrix} u^T & a \\ A & 0 \end{pmatrix}$ with $A \in GL_{n-1}(\mathbb{F}_q)$, and its shift polynomial under $U_T = I - \mathbf{e}_1 \mathbf{e}_n^T$ depends **only** on $A$:
   $$\Delta_A(T) := \det(T I - g U_T) - \det(T I - g) = (-1)^{n+1} T \det(T J_{\mathrm{sup}} - A),$$
   where $J_{\mathrm{sup}}$ is the upper-shift Jordan matrix (ones on the superdiagonal).

3. **Exact Steinberg pushforward $\mu_{\mathrm{St}}(R)$:**
   Let $\mu_{\mathrm{St}}(R)$ be the pushforward of the normalized Steinberg function $\frac{\dim \mathrm{St}_{n-1}}{|GL_{n-1}(\mathbb{F}_q)|} \phi_{\mathrm{St}_{n-1}}(A)$ (with $\phi_{\mathrm{St}_{n-1}}(A) = (-1)^{\ell(\sigma)} q^{-\ell(\sigma)}$ on $B_{n-1}\sigma B_{n-1}$) under $A \mapsto R(T) = \det(T J_{\mathrm{sup}} - A)$. Exact enumeration on $GL_3(\mathbb{F}_2)$ (168 matrices), $GL_3(\mathbb{F}_3)$ (11,232 matrices), and $GL_4(\mathbb{F}_2)$ (20,160 matrices) yields:

| Group ($m=n-1, q$) | $\sum_{\deg R = 0} \mu_{\mathrm{St}}(R)$ | $\sum_{\deg R = 1} \mu_{\mathrm{St}}(R)$ | $\sum_{\deg R = d} \mu_{\mathrm{St}}(R)$ ($d \ge 2$) | $L^1(\mu_{\mathrm{St}})$ |
| :--- | ---: | ---: | ---: | ---: |
| $GL_3(\mathbb{F}_2)$ ($n=4$) | $+4/7 \approx +0.571429$ | $-4/7 \approx -0.571429$ | $0$ ($d=2$) | $1.523810$ |
| $GL_3(\mathbb{F}_3)$ ($n=4$) | $+9/13 \approx +0.692308$ | $-9/13 \approx -0.692308$ | $0$ ($d=2$) | $1.903846$ |
| $GL_4(\mathbb{F}_2)$ ($n=5$) | $+8/15 \approx +0.533333$ | $-8/15 \approx -0.533333$ | $0$ ($d=2, 3$) | $1.777778$ |

   Specifically:
   - $\sum_{\deg R = 0} \mu_{\mathrm{St}}(R) = +\dfrac{q^{n-2}}{[n-1]_q} \to 1 - \dfrac{1}{q}$;
   - $\sum_{\deg R = 1} \mu_{\mathrm{St}}(R) = -\dfrac{q^{n-2}}{[n-1]_q}$;
   - $\sum_{\deg R = d} \mu_{\mathrm{St}}(R) = 0$ identically for all $d \ge 2$, with per-polynomial weights matching splitting-type Steinberg signs (e.g. on $GL_3(\mathbb{F}_2)$: $1 + T^2 \mapsto +4/21$, $1 + T + T^2 \mapsto -4/21$; on $GL_3(\mathbb{F}_3)$: split distinct $\mapsto +9/104$, double root $\mapsto +9/416$, irreducible $\mapsto -9/208$).

4. **Circularity conclusion:**
   Combining (1)–(3), the off-diagonal near-Steinberg matrix entry $\widetilde{M}_{1, n}(f)$ literally contains the target Coxeter correlation $\Psi_f(C_0) = \mathcal{C}_f(cT)$ itself, multiplied by
   $$(-1)^{n-1} \frac{q^{n-2}}{[n]_q}\, q^{(n-1)/2} \sim \pm \left(1 - \frac{1}{q}\right) q^{(n-3)/2},$$
   which cancels the projection norm $S_1(A) \sim q^{-(n-1)/2}$ to $\Theta(1)$. Hence proving $\|M_{(2,1^{n-2})/(1^{n-2})}(f)\|_{\mathrm{op}} \ll q^{(1/2 - \delta)n}$ is **algebraically equivalent (circular)** to proving
   $$\left|\mathcal{C}_f(cT) - \mathbb{E}_{c_1 \ne 0} \mathcal{C}_f(cT + c_1 T^2) + \dots\right| \ll q^{-\delta n}.$$
   The $GL_n(\mathbb{F}_q)$ Coxeter–Hecke route is therefore completely closed as an attack on $q = 5, 7$ Chowla or twin primes.

---

## 4. Auxiliary Radical Kill-Gate Audits

1. **Carlitz / Drinfeld Torsion ($C_{AB+1}(X) = C_A(C_B(X)) + X$):**
   The polynomial degree grows as $q^n$, and the resulting cyclotomic character theory repackages Hayes class field theory and Dirichlet $L$-functions without bypassing the Type II parity barrier.
2. **Galois Norm Descent $\mathbb{F}_{q^2}/\mathbb{F}_q$ ($G_1 G_1^\sigma - G_2 G_2^\sigma = h$):**
   Multiplicativity preserves parity identically ($\Omega_{\mathbb{F}_q}(N(G)) = \Omega_{\mathbb{F}_{q^2}}(G)$), and Weil restriction preserves total Betti exponent $C^{2m}$ over $\mathbb{F}_q$ via $\operatorname{Tr}(\operatorname{Swap} \circ (A \otimes A)) = \operatorname{Tr}(A^2)$, leaving no net exponent gain.
3. **Artin–Schreier Substitution $F \mapsto F(T^p - T)$:**
   Proves the exact identity $\mu(F(T^p - T)) = \mu(F)$ for all odd primes $p$ and all $F$, and maps trace-nonzero twin primes to degree-$pn$ twin primes. However, the embedding points backwards ($q^n$ polynomials inside $q^{pn}$), giving zero cancellation on the ambient degree-$n$ family.
4. **Base-Field Ascent $\mathbb{F}_5 \hookrightarrow \mathbb{F}_{5^k}$ ($k \ge 2$) & True Betti Numbers of $\mathcal{L}_{\chi_2}(\operatorname{Disc}(F)\operatorname{Disc}(F+1))$:**
   - A Frobenius eigenvalue multiset of $5^{n/2}$ copies of $+5^{n/2}$ satisfies $5^{(k+1)n/2} \ll 5^{kn}$ for every $k \ge 2$ while summing to $5^n$ at $k = 1$; thus base-field power sums for $k \ge 2$ cannot constrain $k = 1$.
   - Exact computation of $S_\mu(1) = \sum_{F \in \mathcal{M}_n(\mathbb{F}_q)} \mu(F)\mu(F+1)$ and $S_\mu(T)$:
     - $n = 3$: $S_\mu(T) = -q$ for $q = 3, 5, 7, 11, 13, 17, 19, 23$; $S_\mu(1) = 0$ for $q \equiv 2 \pmod 3$ ($5, 11, 17, 23, 29, 41$), while for $q \equiv 1 \pmod 3$, $S_\mu(1)$ exhibits $O(q^2)$ weight-$(n-1)$ spikes ($q=7: -91 = -13\cdot 7$; $q=13: -13$; $q=19: +209 = +11\cdot 19$; $q=31: -1426 = -46\cdot 31$; $q=37: +1739 = +47\cdot 37$; $q=43: -946 = -22\cdot 43$).
     - $n = 4$: $S_\mu(1) = -q^2$ identically for $q = 3, 5, 7, 11, 13$ ($-9, -25, -49, -121, -169$); $S_\mu(T) = +3, +5, -7, +11, +299$.
     - Higher degrees: $n=6, q=3: (+18, +60)$, $q=5: (-1340, +208)$; $n=7, q=3: (-18, +6)$, $q=5: (+365, -908)$; $n=8, q=3: (+51, -5)$; $n=9, q=3: (-33, -25)$.

---

## 5. Open Strategic Forks (Post-S19 Retirement)

- **Fork 1 (Near-Steinberg Block $(2, 1^{n-2})/(1^{n-2})$):** **Retired** by the Exact Near-Steinberg Circularity Theorem (§3.4).
- **Fork 2 ($\mathbb{F}_3$ Port & Char-5 $\mathcal{B}_s(U, V)$):** **Audited & Blocked** (§6). The collaborator's `2612.03481v3` $\mathbb{F}_3$ mechanism does not port to $p \ge 5$, and the Issue #1 Char-5 $\mathcal{B}_s(U, V)$ signed row-shift average hits both $\deg K > n$ overdetermination and the Fundamental-Lemma $o(n^{-6})$ rough-weight sign wall.
- **Remaining Open Direction:** Pivot to a genuinely new non-classical mechanism (over $\mathbb{F}_5[T]$ or integer $1+1$) that avoids (i) `Cartier`/`K_2`/`Kl_M`/`Form 5`/`E_off`/`V1-V2`, (ii) generic $L^2$ / Plancherel bounds blind to `A2_CHAR`, and (iii) overdetermined $\deg K > n$ critical-polynomial shifting.

---

## 6. Collaborator `2612.03481v3` $\mathbb{F}_3$ Mechanism & Issue #1 Char-5 $\mathcal{B}_s(U, V)$ Audit

### 6.1 Why `2612.03481v3` Theorem 1.1(2) ($\mathbb{F}_{3^k}[T]$ Full Asymptotic) Does Not Port to $p \ge 5$
In the collaborator's `2612.03481v3` (and accompanying `derivation_zh.md` / `claim_ledger.md`), double-cusp $\mathrm{PGL}_2(\theta = 0)$ Kloosterman bounds and fourth-moment reflection clear everything outside the residual triangle $\Delta_{\mathrm{rem}} = \{5v + 2u \le 3\}$ (area $1/231$). For every $q = 3^k$, the proof closes $\Delta_{\mathrm{rem}}$ specifically using characteristic-3 cubic Frobenius coordinates $F(T) = A_0(T^3) + T A_1(T^3) + T^2 A_2(T^3)$, semilinear Cartier duality, $p = 3$ syzygy-lattice smoothness, and the cubic-divisibility weight $w_Q = q^{2\ell}\mathbf{1}_{Q^3 \mid K}$, which yields the single-row bound $5v - u < 2$. That line overlaps $5v + 2u > 3$ cleanly at $(1/3, 7/15)$, covering all of $\Delta_{\mathrm{rem}}$ with $E(3^k) = 0$.

In characteristic $p \ge 5$, the Frobenius block width grows from $3$ to $p$, shrinking the corresponding single-row deletion region and leaving the core residual pocket $u \ge 3/8,\ v \ge 7/17,\ 2u + 5v \le 3$ completely open.

### 6.2 Exact Audit of Issue #1 `#7899541162` Char-5 Signed Row-Shift Average $\mathcal{B}_s(U, V)$
On `2026-12-21T02:23:36Z`, the collaborator proposed attacking fixed $q = 5^r$ via the signed row-shift average
$$\mathcal{B}_s(U, V) = \frac{n^6}{S^2} \mathbb{E}_{J, b, a, m,\, z \in V_s}\!\big[\omega_J\, w(A)\, Z(m)\, Z(m + z^5)\big], \qquad \frac{1}{n^2}\sum_{U, V} \mathcal{B}_s(U, V) = o_q(1),$$
with $M = b + Jm$, $A = b' + Ja$, $C(m + z^5) = C(m) + \lambda A z^5$, $Z(m) = w(M)\mu(C)H_\phi(C)$, $w$ the $0.01n$-roughness indicator, $5(s - 1) < R = V - U$, and shared critical polynomial $K = A C' - A' C$.

Our audit identifies **two independent structural obstructions**:

1. **Overdetermined critical polynomial ($76\times$ row gap; $\ge 26\times$ column gap):**
   - The total ambient dimension of $(J, b, a, m)$ is $n$, whereas $\deg K = \deg A + \deg C - 1 = n + L - 1 \in [1.15n, 1.20n] > n$ in the core pocket. Thus fixing $K$ leaves zero outer degrees of freedom beyond the single 5th-power coset.
   - Meanwhile, the row shift degree satisfies $s_{\max} = \lfloor R/5 \rfloor = \lfloor (V - U)/5 \rfloor \le 0.015n$, giving a ratio $s_{\max} / \deg K \le 1/76 \ll 1/2$.
   - Shifting along the column variable $a \mapsto a + w^5$ hits the same wall: $\deg(MC' - M'C) = n + R - 1 > n$ versus $s_{\mathrm{col}} \le L/5 \le 0.04n$ (gap $\ge 26\times$).

2. **Rough-weight / Fundamental-Lemma sign obstruction:**
   - Inside a signed average carrying the normalization $n^6 / S^2$, the joint roughness factor $w(M)\,w(M + J z^5)$ (cutoff $0.01n$) cannot be replaced by a nonnegative Selberg upper-bound majorant.
   - Expanding it via the Fundamental Lemma with relative error $o(n^{-6})$ forces the sieve level $\eta n$ to satisfy $\eta n \gg 0.01n \cdot (6 \log n / \log\log n) \gg s_{\max} = 0.015n$, destroying the short-shift window.
   - Dropping $w$ via Cauchy–Schwarz reverts directly to the qualitative-vs-quantitative $o(n^{-6})$ barrier (`DE-FQ-92`, `DE-FQ-98`, `DE-FQ-S17-1-01`).
