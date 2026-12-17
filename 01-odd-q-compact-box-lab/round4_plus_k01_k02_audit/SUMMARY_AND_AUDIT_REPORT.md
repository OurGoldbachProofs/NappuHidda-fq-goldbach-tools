# Odd-q Compact-Box Downward Push — Consolidated Round 4 + K01/K02 Audit Archive

## 1. Archive Contents
- `round4/` — Complete, unmodified Round 4 verification package (30 files: 9 Markdown proof documents, 6 compiled Mathlib Lean 4.36.0 modules totaling 91 theorems with zero `sorryAx`, 6 Python exact-identity & gate scripts, `DAG19_review.tsv`, `DAG4.tsv`, `partial_grid.csv`, `run_log.txt`, `SHA256SUMS.txt`).
- `audit_extensions/k01_funnel_and_k02_audit.py` — Pure Python 3 exact `Fraction` audit of K01 Paths 1A ($Q=PA$ + Sawin–Shusterman), 1B ($S_{\mathrm{deep}}$ cross-modulus $E$ swap), 1C (`H02` / `Hybrid.md` §5), and the 5-item `K02` interface ledger.
- `audit_extensions/assault_A_B_exact_audit.py` — Pure Python 3 exact `Fraction` audit of Total Assault Routes A (`exp320` Vaughan Type-II coverage gap + `exp295` `A1/A2/A3`) and B (`(U, V)` & compact-box boundary invariance of `R06`).

## 2. Verified Mathematical Status (Honest Ledger)
- **What is rigorously proved (`round4`)**:
  - Pointwise-in-$H$, projection-free operator norm reduction (`Outer.md` O2): $\sup_H q^{-(d+b)/2} \max\{\|M - S_{\mathrm{deep}}\|_{\mathrm{op}}, \|R_{76k} - S_{\mathrm{deep}}\|_{\mathrm{op}}\} \le q^{-18k + o(n)}$ for real signed Vaughan weights ($U = V = n/16$) across all 66 cells ($d, b \ge 128k, d+b \le 296k$), completely bypassing the refuted `exp295` (`N02/N03/N04`).
  - Quantitative method obstruction (`JointTest.md`): no argument relying solely on single-character Hayes–Weil bounds `(R3)` can surpass `34k` squared saving ($q_0 \ge 417.572 > 359.593$).
  - 91 compiled Mathlib Lean 4.36.0 theorems (`0 sorryAx`, no analytic axioms injected).
- **Why `< 359.593` is NOT yet unconditionally closed (`check_progress.py --gate` exits `2`)**:
  - `R06` / `H02` (`K01`): corner saving at $e=182k, c=218k, j=36k$ is `0` (needs `35k` squared saving for `< 359.593`), completely independent of $(U, V)$ across all 66/66 cells.
  - Path 1A ($Q=PA$ + Sawin–Shusterman): `44k`-wide dead zone $a \in (104k, 148k)$ on 40/66 cells; zero-Betti ceiling $\frac{104}{3}k \approx 34.667k < 35k$ ($q_0 = 371.820$); Sawin–Shusterman Betti $2^{Y_2}$ ($Y_2=252k$) explodes $q_0 \ge 57,357$.
  - Path 1B ($S_{\mathrm{deep}}$ cross-modulus $E$ swap): additive inversion tautology + `JointTest` `34k` ceiling + $2^e$ ($e=182k$) Betti explosion ($q_0 \ge 9,931$).
  - `exp320` Landreau + Hölder on real Vaughan weight $w_2$: covers only $d_b \in [114k, 126k]$ at $(37,37)$ (turns $\alpha \le 0$ for $d_b \le 84k$), leaving a `79.5k`-wide uncovered Type-II band $d_b \in (34.5k, 114k)$ above `Mixed.md` ($s \le 34.5k$).
  - `K02` (outer vector $\ell^2$ budget, non-2 leading coeff, prime powers $\pi^r$, Gevrey boundary) & `L02` (end-to-end Lean theorem) remain open pending `K01`.

## 3. Exact Reproduction Commands (Zero External Dependencies)
```bash
python3 -I -B -X utf8 round4/replay.py --mode python
python3 -I -B -X utf8 round4/check_progress.py --gate   # expected exit code: 2 (honest gate)
python3 -B -I audit_extensions/k01_funnel_and_k02_audit.py
python3 -B -I audit_extensions/assault_A_B_exact_audit.py
```
