# Uniform Cancellation of Möbius-Weighted Shifted Primes in Arithmetic Progressions

**Author**: `nap`  
**Date**: December 2026  
**Deliverables**:
- `main.tex` — Complete standalone LaTeX manuscript (Polymath8-style Notation & Conventions table, self-contained proofs, exact epistemic dependency table).
- `scripts/verify_all.py` — Zero-dependency pure Python 3.10+ verification suite (`22/22` self-tests, deterministic seed `20261220`).
- `results/verify_all.json` — Machine-readable output of `scripts/verify_all.py`.

*(Note: `pdflatex` is not installed in the build environment, so `main.pdf` was not generated; `T22` in `scripts/verify_all.py` performs a strict static LaTeX lint covering brace balance, environment nesting, unique labels, defined references/citations, inline `$` parity, and required sections.)*

---

## Main Results

For real $x \ge 4$, integers $a$ with $1 \le |a| \le x$, and $1 \le Q_1 \le Q_2$, define
$$T(x, a; Q_1, Q_2) := \sum_{\substack{Q_1 \le q \le Q_2 \\ (q, a) = 1}} \mu(q)\,\Bigl(\psi(x; q, a) - \frac{x}{\varphi(q)}\Bigr).$$

1. **Theorem 1 (Full Range $[1, x^{1/2}]$, uniform in $1 \le |a| \le x$)**:
   $$T(x, a; 1, x^{1/2}) \ll x\,(\log\log x)^{3/2}\,(\log x)^{-\theta^*} = o(x),$$
   where $\alpha^* = 1.5296142784\ldots$ is the unique root in $(1, 2)$ of $\alpha\log\alpha - (1 + 2\log 2)\alpha + 3 = 0$ and $\theta^* = 0.0602478244\ldots > 3/50$.
2. **Theorem 2 (Sliding Narrow Sliver up to $x^{1-\gamma}$, uniform in $1 \le |a| \le x$)**:
   For every fixed $\eta \in [0, 1/2)$, $\beta \in (0, 1 - \log 2)$ ($1 - \log 2 = 0.3068528194\ldots$), and $c > 0$, on $Q_1 = x^{1/2+\eta}\exp(-c(\log x)^\beta)$ and $Q_2 = x^{1/2+\eta}$,
   $$T(x, a; Q_1, Q_2) \ll_{\eta,\beta,c} x\,(\log\log x)^{3/2}\,(\log x)^{-\theta(\beta)} = o(x),$$
   where $\alpha_\beta \in (1, \alpha^*)$ solves $f_1(\alpha) - \beta = f_2(\alpha)$ and $\theta(\beta) = f_2(\alpha_\beta) > 0$. On polylogarithmic slivers $W = (\log x)^A$, the saving improves to $(\log x)^{-\theta^*}$.
3. **Corollary 1 (Permanent Retirement of Term I in Binary Goldbach)**:
   Both $T_{\mathrm{slice}}^*(N)$ and its exact $q/\varphi(q)$-weighted companion $T_{\mathrm{slice}}^\varphi(N)$ satisfy $O_A(N(\log\log N)^{3/2}(\log N)^{-\theta^*}) = o(N)$, and via the exact divisor identity for $W_q(\chi_0, \chi; N)$, the $\chi_0 \times \chi$ cross term on $[N^{1/2}/(\log N)^A, N^{1/2}]$ is $O_A(N(\log\log N)^{5/2}(\log\log\log N)^2(\log N)^{-\theta^*}) = o(N)$. Within the balanced $Q = N^{1/2}$ all-$q$ Laplace–Mellin dissection of binary Goldbach, Term II ($I_q^{\mathrm{np}}$) is isolated as the single remaining obstruction.

---

## Reproduction

```sh
python scripts/verify_all.py
```

Exits `0` iff all `22/22` tests pass, rewriting `results/verify_all.json` (UTF-8 without BOM, LF line endings).

---

## Epistemic Honesty Ledger

| Component | Unconditional | With RH / Dirichlet GRH (Alpöge, Nov 2026) |
| :--- | :---: | :---: |
| Step 0 (prime powers, $n=a$, centering $M_0$) | Effective ($O(x e^{-c_1\sqrt{\log x}})$) | Effective ($O(x^{3/4+2\delta_0})$) |
| Step 1A (light-$\omega$, mixed-(1,2) sieve + Shiu) | Effective | Effective |
| Step 1B (heavy-$\omega$, prefix + Brun–Titchmarsh + Lem. 3.1) | Effective | Effective |
| Step 2 ($p \le D$ strip) | Effective | Effective |
| Step 2 Range 1 ($g \ge g_0$, $Q_D$ + $u \mid B^\infty$ + PNT, $C_2=0$) | Effective | Effective |
| Step 2 Range 2 ($f = 1$, $\chi_0$ inside Perron, dVP) | Effective | Effective |
| Step 2 Range 2 ($1 < f \le (\log x)^{60}$, Landau–Page + Siegel) | **Ineffective** | **Effective** (Remark 6.1) |
| Step 2 Range 2 ($(\log x)^{60} < f \le D^2$, Large Sieve) | Effective | Effective |
| Theorem 1 ($[1, x^{1/2}/(\log x)^{10}]$, Bombieri–Vinogradov) | **Ineffective** | **Effective** ($[1, x^{1/2}/(\log x)^3]$) |

*Note on $C_0 = 3/2$*: Directly attained by our self-contained proof (Step 1A gives $(\log\log x)^1$ with no $|a|/\varphi(|a|)$ loss for $\alpha \in [1, 2)$; Step 2 Range 1 gives $(|a|/\varphi(|a|))^3/\log x \ll (\log\log x)^3/\log x$ via the exact $u \mid B^\infty$ factorization, avoiding the primorial Dickman plateau and leaving $C_2 = 0$). For shifts with bounded $|a|/\varphi(|a|)$ (e.g. $a = 2$), replacing Step 1A with shifted-prime Sathe–Selberg bounds (Nair–Tenenbaum 1998 / Ford 2008) lowers $C_0$ to $0$.

---

## Red-Team Repair Checklist (All 10 Incorporated)

1. Exact Selberg variable sign $y_m = \mu(m)/G_a(D)$ (verified vs buggy $\mu^2(m)$ giving `13/27` at `|a|=30, D=15`).
2. Sifting target is $p = |a \pm m|$ (`w_D(m + sigma_0 a)`), never $m$.
3. Mandatory $(k, |a|) = 1$ inside $Q_D(\ell |a|)$ when $(\ell, |a|) > 1$.
4. Explicit $G_a(D)^{-1} < |a|/(\varphi(|a|)\log D)$ tracking for primorial $|a|$ (never assumed $O(1/\log x)$).
5. Explicit $e\max(k_1, k_2) \le D$ truncation in $Q_D$ swap, ensuring $K \le D^2$ and $g' \ge g_0/K_0 \ge x^\delta$.
6. Exact $\mu(h)$ (never $\mu^2(h)$) when decoupling $(s_1', s_2') = 1$ and $(s_1, s_2) = 1$, plus full $(s_i', g')$ decoupling via $u \mid B^\infty$.
7. Primorial Dickman plateau bypassed cleanly via Lemma 3.4 ($u \mid B^\infty$ factorization + unrestricted PNT bound on $M_1(z)$), achieving $C_0 = 3/2$ and $C_2 = 0$ (and Remark 3.5 documents the plateau explicitly).
8. Principal character $\chi_0$ kept strictly inside the smooth Mellin/Perron integral in Range 2 (negative control warns naive $O(2^{\omega(d)})$ blows up to `2.6265 x` at `D = 10`).
9. Step 1A uses exact $\omega(qk) = \omega(q) + \omega_q^*(k)$ and retains $(q, a) = 1$ inside Shiu (1980), eliminating both the primorial-$q$ and primorial-$|a|$ blowups.
10. Step 1B proves $\sum_{p \le x, p \ne a} \alpha^{\omega(|p-a|)} \ll_\alpha (x/\log x)(\log x)^{\alpha-1}$ completely self-contained via prefix factorization, Brun–Titchmarsh, and mixed-(1,2) Selberg sieve (showing primorial $|a|$ strictly helps for $\alpha \in (1, 2)$).
- Plus mandatory $p \le D$ strip before invoking $w_D(p) = 1$.

## What Does Not Follow

Anchored windows $[x^{1/2}/(\log x)^A, x^{1/2+\eta}]$ ($\eta > 0$), logarithmic divisor sums $\sum_{b \le N^c} (\log b)\widetilde{M}_b(N)$, and Term II ($I_q^{\mathrm{np}}$) of binary Goldbach remain outside the reach of this engine.
