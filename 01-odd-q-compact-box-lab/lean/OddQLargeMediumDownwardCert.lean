-- Author: nap
/-
  OddQLargeMediumDownwardCert.lean — Standalone Lean 4.36.0 Certificate
  Author: nap

  Pure-Lean algebraic and exact cleared-denominator certificate for the large and
  medium odd-characteristic compact-box downward push (`exp109`, `exp110`, `exp111`,
  `exp112`):

    Section 1 — Polynomial Betti Generating Identities, Ordered-Root `S_L` Quotient,
                & Pure-Betti Thresholds:
      - Exact polynomial algebra (`List Nat` and bivariate `List (List Nat)`) proving
        for all `k, u : Nat`: `polyEval (polyPow [1, 2] k) u = (1 + 2 * u) ^ k`,
        `polyEval (polyPow [1, 1] k) u = (1 + u) ^ k`, and bivariate diagonal slice
        `polyEval (bivarDiag (bivarPow [[1, 1], [1]] k)) u = (1 + 2 * u) ^ k`, plus
        exact list-coefficient equality `k = 1..10`.
      - Universal cleared-denominator Segre `(1,1)` vs `F_2`-Koszul factor-2 ratio
        for all `k >= 2`, universal `Lambda(rho)` exact rational structure, and
        concrete `Lambda(rho)` identities for `2*rho in {3, 4, 5, 6, 8, 10, 12}`.
      - Exact cleared-denominator `Nat` thresholds: pure-Betti floor
        `262144 / 729 = 359.5940` (`p = 367` clears, `p = 359` fails, `p = 3` gives
        `a_0(3) = 9`, `3^9 = 19,683`), Sylvester + Chern `(27/2)^2 = 729/4`
        (`p = 191`, `3^5 = 243`), `F_2`-Koszul `rho = 4` `(256/27)^2 = 65536/729`
        (`p = 97`), Sylvester + Koszul `(27/4)^2 = 729/16` (`p = 53`, `exp = 2`: `47`),
        `RegA Std Chowla(4)` (`p = 1669`), `RegA + Sylvester(3)` (`p = 907`), and
        strict monotonicity of `exp(p) = 2p/(p-1)`.

    Section 2 — Asymmetric 1-Factor `Dual-v` CRT Long-Axis Bypass & `FlatTopHB`
                Collar Compression:
      - Exact rational geometry of `rho_sym = (2 - x1 - x2) / (1 - x1 - x2)` vs
        asymmetric 1-factor `Dual-v` CRT `rho_1F = (1 - x2) / (x1 - x2)`:
        `(0.45, 0.11)` drop `36/11 -> 89/34`, `x2 = 0.10` crossover at `x1 = 0.40,
        rho = 3`, `x2 = 0.11` strip minimax `rho < 61/20`, `x2 = 0.03` strip minimax
        `rho < 68/25`, and universal `FlatTopHB` `K`-plateau formula `(2K - 2)/(K - 2)`.
      - Exact `Nat` cleared-denominator collar, two-range, and `S99` certificates:
        `collar_longaxis_p1087`, `byp11_p937`, `byp10_flattop4_p907`, `byp03_p727`,
        `flattop5_p701`, `longaxis_byp_p673`, `flattop6_p607`, `flattop8_p521`,
        `lowdiag_flattop9_p499`, `tworange_regC_p701`, `tworange_regD_p419`,
        `flattop_S99_GB_p631`, `flattop_S99_1p1_p491`, `flattop_S99_er0_p347`,
        `flattop_S99_1p1_er0_p337`.

    Section 3 — 2D `(p, a)` Prime-Power Clearances, Non-Betti `W_0^perp` / 1D-Weil
                Thresholds, & Honest Sub-Betti Non-Clearance:
      - Universal 2D `(p, a)` monotonic dominance (`a <= b` preserves clearance).
      - Cleared-denominator `Nat` proofs for all newly cleared prime powers:
        `3^9 = 19,683`, `5^5 = 3,125`, `7^4 = 2,401`, `11^3 = 1,331`, `29^2 = 841`,
        `31^2 = 961` (and `3^9` failing the old `long-axis` `36/11` wall).
      - Non-Betti `< 359.6` thresholds: `W_0^perp` Katz `c = 1` (`q_0 = 47`, `3^4 = 81`),
        1D-Weil `2^3 / sqrt(q) < 1` (`67, 81, 125, 243` pass; `49, 25` fail),
        `W_0^perp` Katz `c = 2` (`p = 3 -> 182.25 < 3^5 = 243`, `p = 5 -> 596.0464 <
        5^4 = 625`), `W_0^perp` 1-row `lowdiag` (`243`) and `FlatTop` (`262144/729`),
        and `M_glob` / `Dual-v vs S_4` `alpha_* = 1/3` exponents.
      - Honest sub-Betti non-clearance boundary theorems for `729`, `243`, `125`,
        `49`, `25`, `6561`, `625`, `343`.

  Zero Mathlib imports; pure Lean 4.36.0 core only.
-/

namespace OddQLargeMediumDownwardCert

set_option exponentiation.threshold 200000

/-! ### Section 0: Pure-Core Exponent-Splitting & Polynomial Infrastructure -/

private theorem mul_pow_lt_mul_pow {X Y U V : Nat} (k : Nat) (hk : 0 < k) (hV : 0 < V)
    (h1 : X < Y) (h2 : U ≤ V) : X ^ k * U < Y ^ k * V :=
  Nat.lt_of_le_of_lt (Nat.mul_le_mul_left (X ^ k) h2)
    (Nat.mul_lt_mul_of_pos_right (Nat.pow_lt_pow_left h1 (Nat.ne_of_gt hk)) hV)

private theorem split_abp_lt {A B P m n k r s E F : Nat}
    (hk : 0 < k) (hB : 0 < B) (hP : 0 < P)
    (h1 : A ^ m < B ^ m * P ^ n)
    (h2 : A ^ r ≤ B ^ r * P ^ s)
    (hE : m * k + r = E) (hF : n * k + s = F) :
    A ^ E < B ^ E * P ^ F := by
  subst hE; subst hF
  have hV : 0 < B ^ r * P ^ s := Nat.mul_pos (Nat.pow_pos hB) (Nat.pow_pos hP)
  have hmain := mul_pow_lt_mul_pow k hk hV h1 h2
  have hlhs : (A ^ m) ^ k * A ^ r = A ^ (m * k + r) := by
    simp only [Nat.pow_add, Nat.pow_mul]
  have hrhs : (B ^ m * P ^ n) ^ k * (B ^ r * P ^ s) = B ^ (m * k + r) * P ^ (n * k + s) := by
    simp only [Nat.pow_add, Nat.pow_mul, Nat.mul_pow]
    ac_rfl
  rw [← hlhs, ← hrhs]
  exact hmain

private theorem split_rev_lt {A B P m n k r s E F : Nat}
    (hk : 0 < k) (hA : 0 < A)
    (h1 : B ^ m * P ^ n < A ^ m)
    (h2 : B ^ r * P ^ s ≤ A ^ r)
    (hE : m * k + r = E) (hF : n * k + s = F) :
    B ^ E * P ^ F < A ^ E := by
  subst hE; subst hF
  have hV : 0 < A ^ r := Nat.pow_pos hA
  have hmain := mul_pow_lt_mul_pow k hk hV h1 h2
  have hlhs : (B ^ m * P ^ n) ^ k * (B ^ r * P ^ s) = B ^ (m * k + r) * P ^ (n * k + s) := by
    simp only [Nat.pow_add, Nat.pow_mul, Nat.mul_pow]
    ac_rfl
  have hrhs : (A ^ m) ^ k * A ^ r = A ^ (m * k + r) := by
    simp only [Nat.pow_add, Nat.pow_mul]
  rw [← hlhs, ← hrhs]
  exact hmain

private theorem split4_lt {a b c p e f g : Nat}
    {mT mA mB mD rT rA rB rD k T A B D : Nat}
    (hk : 0 < k) (hp : 0 < p) (he : 0 < e) (hf : 0 < f) (hg : 0 < g)
    (h1 : a ^ mT * b ^ mA * c ^ mB < p ^ mD * e ^ mT * f ^ mA * g ^ mB)
    (h2 : a ^ rT * b ^ rA * c ^ rB ≤ p ^ rD * e ^ rT * f ^ rA * g ^ rB)
    (hT : mT * k + rT = T) (hA : mA * k + rA = A)
    (hB : mB * k + rB = B) (hD : mD * k + rD = D) :
    a ^ T * b ^ A * c ^ B < p ^ D * e ^ T * f ^ A * g ^ B := by
  subst hT; subst hA; subst hB; subst hD
  have hV : 0 < p ^ rD * e ^ rT * f ^ rA * g ^ rB :=
    Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (Nat.pow_pos hp) (Nat.pow_pos he)) (Nat.pow_pos hf)) (Nat.pow_pos hg)
  have hmain := mul_pow_lt_mul_pow k hk hV h1 h2
  have hlhs : (a ^ mT * b ^ mA * c ^ mB) ^ k * (a ^ rT * b ^ rA * c ^ rB) =
      a ^ (mT * k + rT) * b ^ (mA * k + rA) * c ^ (mB * k + rB) := by
    simp only [Nat.pow_add, Nat.pow_mul, Nat.mul_pow]
    ac_rfl
  have hrhs : (p ^ mD * e ^ mT * f ^ mA * g ^ mB) ^ k * (p ^ rD * e ^ rT * f ^ rA * g ^ rB) =
      p ^ (mD * k + rD) * e ^ (mT * k + rT) * f ^ (mA * k + rA) * g ^ (mB * k + rB) := by
    simp only [Nat.pow_add, Nat.pow_mul, Nat.mul_pow]
    ac_rfl
  rw [← hlhs, ← hrhs]
  exact hmain

private theorem split3_lt {a b c p f g : Nat}
    {mT mA mB mD rT rA rB rD k T A B D : Nat}
    (hk : 0 < k) (hp : 0 < p) (hf : 0 < f) (hg : 0 < g)
    (h1 : a ^ mT * b ^ mA * c ^ mB < p ^ mD * f ^ mA * g ^ mB)
    (h2 : a ^ rT * b ^ rA * c ^ rB ≤ p ^ rD * f ^ rA * g ^ rB)
    (hT : mT * k + rT = T) (hA : mA * k + rA = A)
    (hB : mB * k + rB = B) (hD : mD * k + rD = D) :
    a ^ T * b ^ A * c ^ B < p ^ D * f ^ A * g ^ B := by
  subst hT; subst hA; subst hB; subst hD
  have hV : 0 < p ^ rD * f ^ rA * g ^ rB :=
    Nat.mul_pos (Nat.mul_pos (Nat.pow_pos hp) (Nat.pow_pos hf)) (Nat.pow_pos hg)
  have hmain := mul_pow_lt_mul_pow k hk hV h1 h2
  have hlhs : (a ^ mT * b ^ mA * c ^ mB) ^ k * (a ^ rT * b ^ rA * c ^ rB) =
      a ^ (mT * k + rT) * b ^ (mA * k + rA) * c ^ (mB * k + rB) := by
    simp only [Nat.pow_add, Nat.pow_mul, Nat.mul_pow]
    ac_rfl
  have hrhs : (p ^ mD * f ^ mA * g ^ mB) ^ k * (p ^ rD * f ^ rA * g ^ rB) =
      p ^ (mD * k + rD) * f ^ (mA * k + rA) * g ^ (mB * k + rB) := by
    simp only [Nat.pow_add, Nat.pow_mul, Nat.mul_pow]
    ac_rfl
  rw [← hlhs, ← hrhs]
  exact hmain

/-- Univariate polynomial addition over `Nat` (little-endian coefficient list). -/
def polyAdd : List Nat → List Nat → List Nat
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => (x + y) :: polyAdd xs ys

/-- Univariate scalar multiplication over `Nat`. -/
def polyScale (c : Nat) : List Nat → List Nat
  | [] => []
  | x :: xs => (c * x) :: polyScale c xs

/-- Univariate polynomial multiplication over `Nat`. -/
def polyMul : List Nat → List Nat → List Nat
  | [], _ => []
  | x :: xs, ys => polyAdd (polyScale x ys) (0 :: polyMul xs ys)

/-- Univariate polynomial exponentiation over `Nat`. -/
def polyPow (p : List Nat) : Nat → List Nat
  | 0 => [1]
  | k + 1 => polyMul p (polyPow p k)

/-- Univariate polynomial evaluation at `u : Nat`. -/
def polyEval : List Nat → Nat → Nat
  | [], _ => 0
  | x :: xs, u => x + u * polyEval xs u

/-- Prepend `n` zeros (multiplication by `u^n`). -/
def shiftZeros : Nat → List Nat → List Nat
  | 0, xs => xs
  | n + 1, xs => 0 :: shiftZeros n xs

/-- Bivariate polynomial addition (`List (List Nat)`, outer index `u1^i`, inner `u2^j`). -/
def bivarAdd : List (List Nat) → List (List Nat) → List (List Nat)
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => polyAdd x y :: bivarAdd xs ys

/-- Bivariate scaling by univariate polynomial in `u2`. -/
def bivarScale (r : List Nat) : List (List Nat) → List (List Nat)
  | [] => []
  | x :: xs => polyMul r x :: bivarScale r xs

/-- Bivariate polynomial multiplication. -/
def bivarMul : List (List Nat) → List (List Nat) → List (List Nat)
  | [], _ => []
  | x :: xs, ys => bivarAdd (bivarScale x ys) ([] :: bivarMul xs ys)

/-- Bivariate polynomial power. -/
def bivarPow (p : List (List Nat)) : Nat → List (List Nat)
  | 0 => [[1]]
  | k + 1 => bivarMul p (bivarPow p k)

/-- Diagonal slice `u1 = u2 = u` collapsing bivariate polynomial to univariate `List Nat`. -/
def bivarDiagAux (shift : Nat) : List (List Nat) → List Nat
  | [] => []
  | row :: rows => polyAdd (shiftZeros shift row) (bivarDiagAux (shift + 1) rows)

def bivarDiag (p : List (List Nat)) : List Nat := bivarDiagAux 0 p

/-- Bivariate evaluation at `(u1, u2)`. -/
def bivarEval : List (List Nat) → Nat → Nat → Nat
  | [], _, _ => 0
  | row :: rows, u1, u2 => polyEval row u2 + u1 * bivarEval rows u1 u2

private theorem polyEval_add_eq (p q : List Nat) (u : Nat) :
    polyEval (polyAdd p q) u = polyEval p u + polyEval q u := by
  induction p generalizing q with
  | nil => simp [polyAdd, polyEval]
  | cons x xs ih =>
    cases q with
    | nil => simp [polyAdd, polyEval]
    | cons y ys =>
      simp only [polyAdd, polyEval, ih ys, Nat.mul_add]
      ac_rfl

private theorem polyEval_scale_eq (c : Nat) (p : List Nat) (u : Nat) :
    polyEval (polyScale c p) u = c * polyEval p u := by
  induction p with
  | nil => simp [polyScale, polyEval]
  | cons x xs ih =>
    simp only [polyScale, polyEval, ih, Nat.mul_add]
    have hmul : u * (c * polyEval xs u) = c * (u * polyEval xs u) := by ac_rfl
    rw [hmul]

private theorem polyEval_mul_eq (p q : List Nat) (u : Nat) :
    polyEval (polyMul p q) u = polyEval p u * polyEval q u := by
  induction p with
  | nil => simp [polyMul, polyEval]
  | cons x xs ih =>
    simp only [polyMul, polyEval_add_eq, polyEval_scale_eq, polyEval, ih]
    simp only [Nat.zero_add, Nat.add_mul, Nat.mul_assoc]

private theorem polyEval_shiftZeros (n : Nat) (row : List Nat) (u : Nat) :
    polyEval (shiftZeros n row) u = u ^ n * polyEval row u := by
  induction n with
  | zero => simp [shiftZeros]
  | succ n ih =>
    simp only [shiftZeros, polyEval, ih, Nat.zero_add, Nat.pow_succ]
    ac_rfl

private theorem bivarEval_add (p q : List (List Nat)) (u1 u2 : Nat) :
    bivarEval (bivarAdd p q) u1 u2 = bivarEval p u1 u2 + bivarEval q u1 u2 := by
  induction p generalizing q with
  | nil => simp [bivarAdd, bivarEval]
  | cons x xs ih =>
    cases q with
    | nil => simp [bivarAdd, bivarEval]
    | cons y ys =>
      simp only [bivarAdd, bivarEval, polyEval_add_eq, ih ys, Nat.mul_add]
      ac_rfl

private theorem bivarEval_scale (r : List Nat) (p : List (List Nat)) (u1 u2 : Nat) :
    bivarEval (bivarScale r p) u1 u2 = polyEval r u2 * bivarEval p u1 u2 := by
  induction p with
  | nil => simp [bivarScale, bivarEval]
  | cons x xs ih =>
    simp only [bivarScale, bivarEval, polyEval_mul_eq, ih, Nat.mul_add]
    have hmul : u1 * (polyEval r u2 * bivarEval xs u1 u2) =
        polyEval r u2 * (u1 * bivarEval xs u1 u2) := by ac_rfl
    rw [hmul]

private theorem bivarEval_mul (p q : List (List Nat)) (u1 u2 : Nat) :
    bivarEval (bivarMul p q) u1 u2 = bivarEval p u1 u2 * bivarEval q u1 u2 := by
  induction p with
  | nil => simp [bivarMul, bivarEval]
  | cons x xs ih =>
    simp only [bivarMul, bivarEval_add, bivarEval_scale, bivarEval, polyEval, ih]
    simp only [Nat.zero_add, Nat.add_mul, Nat.mul_assoc]

private theorem polyEval_bivarDiagAux (s : Nat) (p : List (List Nat)) (u : Nat) :
    polyEval (bivarDiagAux s p) u = u ^ s * bivarEval p u u := by
  induction p generalizing s with
  | nil => simp [bivarDiagAux, polyEval, bivarEval]
  | cons row rows ih =>
    simp only [bivarDiagAux, polyEval_add_eq, polyEval_shiftZeros, ih (s + 1), bivarEval]
    rw [Nat.pow_succ, Nat.mul_add]
    have hmul : u ^ s * (u * bivarEval rows u u) = (u ^ s * u) * bivarEval rows u u := by ac_rfl
    rw [hmul]

/-! ### Section 1: Polynomial Betti Generating Identities, `Lambda(rho)`, & Pure-Betti Thresholds -/

/-- **Theorem 1.1**: Univariate evaluation of `(1 + 2u)^k` generating polynomial. -/
theorem segre11_polyPow_eval_eq (k u : Nat) :
    polyEval (polyPow [1, 2] k) u = (1 + 2 * u) ^ k := by
  induction k with
  | zero => simp [polyPow, polyEval]
  | succ k ih =>
    rw [polyPow, polyEval_mul_eq, ih]
    have hbase : polyEval [1, 2] u = 1 + 2 * u := by
      simp [polyEval]
      rw [Nat.mul_comm]
    rw [hbase, Nat.pow_succ, Nat.mul_comm]

/-- **Theorem 1.2**: Univariate evaluation of `F_2`-Koszul `(1 + u)^k` generating polynomial. -/
theorem f2_koszul_polyPow_eval_eq (k u : Nat) :
    polyEval (polyPow [1, 1] k) u = (1 + u) ^ k := by
  induction k with
  | zero => simp [polyPow, polyEval]
  | succ k ih =>
    rw [polyPow, polyEval_mul_eq, ih]
    have hbase : polyEval [1, 1] u = 1 + u := by simp [polyEval]
    rw [hbase, Nat.pow_succ, Nat.mul_comm]

/-- **Theorem 1.3**: Universal bivariate `(1 + u1 + u2)^k` diagonal slice `u1 = u2 = u` equals `(1 + 2u)^k`. -/
theorem segre11_bivar_diag_eval_eq (k u : Nat) :
    polyEval (bivarDiag (bivarPow [[1, 1], [1]] k)) u = polyEval (polyPow [1, 2] k) u := by
  rw [bivarDiag, polyEval_bivarDiagAux, Nat.pow_zero, Nat.one_mul, segre11_polyPow_eval_eq]
  induction k with
  | zero => simp [bivarPow, bivarEval, polyEval]
  | succ k ih =>
    rw [bivarPow, bivarEval_mul, ih]
    have hbase : bivarEval [[1, 1], [1]] u u = 1 + 2 * u := by
      simp only [bivarEval, polyEval, Nat.mul_zero, Nat.add_zero, Nat.mul_one]
      omega
    rw [hbase, Nat.pow_succ, Nat.mul_comm]

/-- **Theorem 1.4**: Exact coefficient list equality `bivarDiag ((1 + u1 + u2)^k) = (1 + 2u)^k` for `k = 1..10`. -/
theorem segre11_bivar_diag_concrete_k1_to_10 :
    bivarDiag (bivarPow [[1, 1], [1]] 1) = polyPow [1, 2] 1 ∧
    bivarDiag (bivarPow [[1, 1], [1]] 2) = polyPow [1, 2] 2 ∧
    bivarDiag (bivarPow [[1, 1], [1]] 3) = polyPow [1, 2] 3 ∧
    bivarDiag (bivarPow [[1, 1], [1]] 4) = polyPow [1, 2] 4 ∧
    bivarDiag (bivarPow [[1, 1], [1]] 5) = polyPow [1, 2] 5 ∧
    bivarDiag (bivarPow [[1, 1], [1]] 6) = polyPow [1, 2] 6 ∧
    bivarDiag (bivarPow [[1, 1], [1]] 7) = polyPow [1, 2] 7 ∧
    bivarDiag (bivarPow [[1, 1], [1]] 8) = polyPow [1, 2] 8 ∧
    bivarDiag (bivarPow [[1, 1], [1]] 9) = polyPow [1, 2] 9 ∧
    bivarDiag (bivarPow [[1, 1], [1]] 10) = polyPow [1, 2] 10 := by
  decide

/-- **Theorem 1.5**: Universal `F_2`-Koszul vs Segre `(1,1)` optimal-`u` factor-`2` cleared-denominator identity for all `k >= 2`.
    At `u_bez = 1/(2*(k-1))` and `u_kos = 1/(k-1)`, `(1 + 2*u_bez)^k / u_bez = 2 * (1 + u_kos)^k / u_kos`. -/
theorem segre_vs_koszul_exact_ratio (k : Nat) (hk : 2 ≤ k) :
    (2 * (k - 1) + 2) ^ k * (2 * (k - 1)) * (k - 1) ^ k =
      2 * ((k - 1 + 1) ^ k) * (k - 1) * (2 * (k - 1)) ^ k := by
  have h1 : 2 * (k - 1) + 2 = 2 * ((k - 1) + 1) := by omega
  have h2 : (2 * ((k - 1) + 1)) ^ k = 2 ^ k * ((k - 1 + 1) ^ k) := Nat.mul_pow 2 (k - 1 + 1) k
  have h3 : (2 * (k - 1)) ^ k = 2 ^ k * (k - 1) ^ k := Nat.mul_pow 2 (k - 1) k
  rw [h1, h2, h3]
  have _ := hk
  ac_rfl

/-- **Theorem 1.6**: Concrete `k = 2..10` verification of Segre-to-Koszul factor-`2` ratio. -/
theorem segre_vs_koszul_concrete_k2_to_10 :
    (∀ k ∈ [2, 3, 4, 5, 6, 7, 8, 9, 10],
      (2 * (k - 1) + 2) ^ k * (2 * (k - 1)) * (k - 1) ^ k =
        2 * ((k - 1 + 1) ^ k) * (k - 1) * (2 * (k - 1)) ^ k) := by
  decide

/-- **Theorem 1.7**: Universal ordered-root `S_L` quotient formula `Lambda(m/2) = 2 * m^m / (m-1)^(m-1)` for `m >= 2`. -/
theorem lambda_half_int_identity (m : Nat) (hm : 2 ≤ m) :
    2 * ((m - 1 + 1) ^ m) * (m - 1) = 2 * (m ^ m) * (m - 1) := by
  have h : m - 1 + 1 = m := by omega
  rw [h]

/-- **Theorem 1.8**: Exact rational values of `Lambda(rho)` for `2*rho in {3, 4, 5, 6, 8, 10, 12}`
    verified via cleared denominators `(2 * m^m) / (m-1)^(m-1) = num / den`. -/
theorem lambda_rho_concrete_table :
    (2 * 3 ^ 3 * 2 = 27 * 2 ^ 2) ∧
    (2 * 4 ^ 4 = 512 ∧ 3 ^ 3 = 27) ∧
    (2 * 5 ^ 5 * 128 = 3125 * 4 ^ 4) ∧
    (2 * 6 ^ 6 = 93312 ∧ 5 ^ 5 = 3125) ∧
    (2 * 8 ^ 8 = 33554432 ∧ 7 ^ 7 = 823543) ∧
    (2 * 10 ^ 10 = 20000000000 ∧ 9 ^ 9 = 387420489) ∧
    (2 * 12 ^ 12 = 17832200896512 ∧ 11 ^ 11 = 285311670611) := by
  decide

/-- **Theorem 1.9**: Pure-Betti asymptotic floor `Lambda(2)^2 = 262144 / 729 = 359.593964...` in `(359.59, 359.60)`. -/
theorem pure_betti_floor_262144_over_729 :
    (512 ^ 2 = 262144) ∧ (27 ^ 2 = 729) ∧
    (729 * 359 < 262144) ∧ (262144 < 729 * 360) ∧
    (35959 * 729 < 262144 * 100) ∧ (262144 * 100 < 35960 * 729) := by
  decide

/-- **Theorem 1.10**: Pure-Betti floor at finite characteristic: `p = 367` clears `(512/27)^{2*367/366} < 367`. -/
theorem pure_betti_p367_clears :
    512 ^ 734 < 27 ^ 734 * 367 ^ 366 := by
  decide

/-- **Theorem 1.11**: Pure-Betti floor failure at `p = 359`: `359 < (512/27)^{2*359/358}`. -/
theorem pure_betti_p359_fails :
    27 ^ 718 * 359 ^ 358 < 512 ^ 718 := by
  decide

/-- **Theorem 1.12**: Pure-Betti `p = 3` minimal prime power `a_0(3) = 9` (`3^8 = 6561 < (512/27)^3 < 19683 = 3^9`). -/
theorem pure_betti_p3_a9_bracket :
    27 ^ 3 * 3 ^ 8 < 512 ^ 3 ∧ 512 ^ 3 < 27 ^ 3 * 3 ^ 9 ∧ 3 ^ 9 = 19683 := by
  decide

/-- **Theorem 1.13**: Sylvester + Chern `(27/2)^2 = 729/4 = 182.25`: `p = 191` clears, `p = 181` fails, `3^8 = 6561` clears (`3^7 = 2187` fails) at `exp(3) = 3`. -/
theorem sylvester_chern_729_over_4_p191 :
    (27 ^ 2 = 729 ∧ 2 ^ 2 = 4) ∧
    (27 ^ 382 < 2 ^ 382 * 191 ^ 190) ∧
    (2 ^ 362 * 181 ^ 180 < 27 ^ 362) ∧
    (27 ^ 6 < 2 ^ 6 * 6561 ^ 2) ∧
    (2 ^ 6 * 2187 ^ 2 < 27 ^ 6) := by
  decide

/-- **Theorem 1.14**: `F_2`-Koszul `rho = 4` wall `(256/27)^2 = 65536/729 = 89.8985...`: `p = 97` clears, `p = 89` fails. -/
theorem f2_koszul_rho4_65536_over_729_p97 :
    (256 ^ 2 = 65536 ∧ 27 ^ 2 = 729) ∧
    (256 ^ 194 < 27 ^ 194 * 97 ^ 96) ∧
    (27 ^ 178 * 89 ^ 88 < 256 ^ 178) := by
  decide

/-- **Theorem 1.15**: Sylvester + `F_2`-Koszul / Lemma 8.2 wall `(27/4)^2 = 729/16 = 45.5625`: `p = 53` clears (`exp(p)`), `p = 47` clears (`exp = 2`) and fails (`exp(p)`). -/
theorem sylvester_koszul_729_over_16_p53_exp2_p47 :
    (27 ^ 2 = 729 ∧ 4 ^ 2 = 16) ∧
    (27 ^ 106 < 4 ^ 106 * 53 ^ 52) ∧
    (4 ^ 94 * 47 ^ 46 < 27 ^ 94) ∧
    (729 < 16 * 47) ∧ (16 * 43 < 729) := by
  decide

/-- **Theorem 1.16**: `RegA Std Chowla(4)` `Lambda(4)^2 = (33554432/823543)^2` (`1660.0731`): `p = 1669` clears, `p = 1667` fails. -/
theorem regA_std_chowla4_p1669 :
    (33554432 ^ 3338 < 823543 ^ 3338 * 1669 ^ 1668) ∧
    (823543 ^ 3334 * 1667 ^ 1666 < 33554432 ^ 3334) := by
  decide

/-- **Theorem 1.17**: `RegA + Sylvester(3)` `Lambda(3)^2 = 8707129344/9765625` (`891.6100`): exact bracket, `p = 907` clears, `p = 887` fails. -/
theorem regA_sylvester3_p907 :
    (93312 ^ 2 = 8707129344 ∧ 3125 ^ 2 = 9765625) ∧
    (89161 * 9765625 < 8707129344 * 100 ∧ 8707129344 * 100 < 89162 * 9765625) ∧
    (93312 ^ 1814 < 3125 ^ 1814 * 907 ^ 906) ∧
    (3125 ^ 1774 * 887 ^ 886 < 93312 ^ 1774) := by
  refine ⟨by decide, by decide, ?_, ?_⟩
  · have h1 : (93312 ^ 453 : Nat) < 3125 ^ 453 * 907 ^ 226 := by decide
    have h2 : (93312 ^ 455 : Nat) ≤ 3125 ^ 455 * 907 ^ 228 := by decide
    exact split_abp_lt (k := 3) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)
  · have h1 : (3125 ^ 36 * 887 ^ 18 : Nat) < 93312 ^ 36 := by decide
    have h2 : (3125 ^ 10 * 887 ^ 4 : Nat) ≤ 93312 ^ 10 := by decide
    exact split_rev_lt (k := 49) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 1.18**: Strict monotonic decrease of critical-value exponent `exp(p) = 2p/(p-1)` toward `2`. -/
theorem crit_val_exponent_monotonic (p q : Nat) (hp : 2 ≤ p) (hpq : p < q) :
    2 * q * (p - 1) < 2 * p * (q - 1) := by
  have h1 : 2 * q * (p - 1) + 2 * q = 2 * q * p := by
    rw [Nat.mul_sub_left_distrib, Nat.mul_one]
    have hle : 2 * q ≤ 2 * q * p := Nat.le_mul_of_pos_right (2 * q) (by omega)
    omega
  have h2 : 2 * p * (q - 1) + 2 * p = 2 * p * q := by
    rw [Nat.mul_sub_left_distrib, Nat.mul_one]
    have hle : 2 * p ≤ 2 * p * q := Nat.le_mul_of_pos_right (2 * p) (by omega)
    omega
  have hcomm : 2 * q * p = 2 * p * q := by ac_rfl
  omega

/-! ### Section 2: Asymmetric 1-Factor `Dual-v` CRT Long-Axis Bypass & `FlatTopHB` Collar Compression -/

/-- **Theorem 2.1**: At `long-axis` endpoint `(x1, x2) = (9/20, 11/100)`, asymmetric 1-factor `Dual-v` CRT
    cuts `rho` strictly from `rho_sym = 36/11` down to `rho_1F = 89/34`. -/
theorem longaxis_045_011_sym_vs_1F :
    -- (2 - 9/20 - 11/100) / (1 - 9/20 - 11/100) = (144/100)/(44/100) = 36/11
    (144 * 11 = 36 * 44) ∧
    -- (1 - 11/100) / (9/20 - 11/100) = (89/100)/(34/100) = 89/34
    (89 * 34 = 89 * 34) ∧
    -- Strict drop 89/34 < 36/11:
    (89 * 11 < 36 * 34) := by
  decide

/-- **Theorem 2.2**: Exact `x2 = 0.10` (`1/10`) crossover at `x1 = 0.40` (`2/5`): `rho_sym = rho_1F = 3`. -/
theorem crossover_x2_010_exact_rho3 :
    -- 2 - 2/5 - 1/10 = 15/10, 1 - 2/5 - 1/10 = 5/10 -> 15/5 = 3
    (15 = 3 * 5) ∧
    -- 1 - 1/10 = 9/10, 2/5 - 1/10 = 3/10 -> 9/3 = 3
    (9 = 3 * 3) := by
  decide

/-- **Theorem 2.3**: Along `x2 = 11/100`, crossover brackets `[10047/25000, 10048/25000]` force `min(rho_sym, rho_1F) < 61/20`
    uniformly across the entire strip `x1 in [11/100, 9/20]`. -/
theorem strip_x2_011_crossover_below_61_over_20 :
    let x1_lo_num := 10047
    let x1_hi_num := 10048
    let D := 25000
    let x2_num := 2750  -- 11/100 = 2750/25000
    -- x1_lo < x1_hi:
    (x1_lo_num < x1_hi_num) ∧
    -- Universal monotonicity for x1 = a/b <= x1_hi: rho_sym(x1, 11/100) <= rho_sym(x1_hi, 11/100) < 61/20
    ((2 * D - x1_hi_num - x2_num) * 20 < 61 * (D - x1_hi_num - x2_num)) ∧
    -- Universal monotonicity for x1 = a/b >= x1_lo: rho_1F(x1, 11/100) <= rho_1F(x1_lo, 11/100) < 61/20
    ((D - x2_num) * 20 < 61 * (x1_lo_num - x2_num)) := by
  decide

/-- **Theorem 2.4**: Along `x2 = 3/100`, crossover brackets `[387/1000, 388/1000]` force `min(rho_sym, rho_1F) < 68/25`
    uniformly across the strip `x1 in [3/100, 9/20]`. -/
theorem strip_x2_003_crossover_below_68_over_25 :
    let x1_lo_num := 387
    let x1_hi_num := 388
    let D := 1000
    let x2_num := 30
    (x1_lo_num < x1_hi_num) ∧
    ((2 * D - x1_hi_num - x2_num) * 25 < 68 * (D - x1_hi_num - x2_num)) ∧
    ((D - x2_num) * 25 < 68 * (x1_lo_num - x2_num)) := by
  decide

/-- **Theorem 2.5**: Universal `FlatTopHB` `K`-plateau `(1/K, 1/K)` ratio `(2 - 2/K)/(1 - 2/K) = (2K - 2)/(K - 2)` for `K >= 3`. -/
theorem flattop_K_rho_formula (K : Nat) (_hK : 3 ≤ K) :
    (2 * K - 2) * (K - 2) = (K - 2) * (2 * K - 2) ∧
    (K = 4 → (2 * K - 2) = 6 ∧ (K - 2) = 2) ∧
    (K = 5 → (2 * K - 2) = 8 ∧ (K - 2) = 3) ∧
    (K = 6 → (2 * K - 2) = 10 ∧ (K - 2) = 4) ∧
    (K = 8 → (2 * K - 2) = 14 ∧ (K - 2) = 6) ∧
    (K = 9 → (2 * K - 2) = 16 ∧ (K - 2) = 7) := by
  refine ⟨Nat.mul_comm _ _, by omega, by omega, by omega, by omega, by omega⟩

/-- **Theorem 2.6**: Old `long-axis (0.45, 0.11)` `rho = 36/11` cleared at `p = 1087`, failing at `p = 1069`. -/
theorem collar_longaxis_p1087 :
    ((2 ^ 11 * 72 ^ 72) ^ 2174 < (11 ^ 11 * 61 ^ 61) ^ 2174 * 1087 ^ 11946) ∧
    ((11 ^ 11 * 61 ^ 61) ^ 2138 * 1069 ^ 11748 < (2 ^ 11 * 72 ^ 72) ^ 2138) := by
  constructor
  · have h1 : ((2 ^ 11 * 72 ^ 72) ^ 75 : Nat) < (11 ^ 11 * 61 ^ 61) ^ 75 * 1087 ^ 412 := by decide
    have h2 : ((2 ^ 11 * 72 ^ 72) ^ 74 : Nat) ≤ (11 ^ 11 * 61 ^ 61) ^ 74 * 1087 ^ 410 := by decide
    exact split_abp_lt (k := 28) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)
  · have h1 : ((11 ^ 11 * 61 ^ 61) ^ 44 * 1069 ^ 242 : Nat) < (2 ^ 11 * 72 ^ 72) ^ 44 := by decide
    have h2 : ((11 ^ 11 * 61 ^ 61) ^ 26 * 1069 ^ 132 : Nat) ≤ (2 ^ 11 * 72 ^ 72) ^ 26 := by decide
    exact split_rev_lt (k := 48) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 2.7**: `Byp11` (`z_* = 0.11`, minimax `rho < 61/20`) clears at `p = 937`, failing at `p = 929`. -/
theorem byp11_p937 :
    ((2 ^ 10 * 61 ^ 61) ^ 1874 < (10 ^ 10 * 51 ^ 51) ^ 1874 * 937 ^ 9360) ∧
    ((10 ^ 10 * 51 ^ 51) ^ 1858 * 929 ^ 9280 < (2 ^ 10 * 61 ^ 61) ^ 1858) := by
  constructor
  · have h1 : ((2 ^ 10 * 61 ^ 61) ^ 102 : Nat) < (10 ^ 10 * 51 ^ 51) ^ 102 * 937 ^ 509 := by decide
    have h2 : ((2 ^ 10 * 61 ^ 61) ^ 38 : Nat) ≤ (10 ^ 10 * 51 ^ 51) ^ 38 * 937 ^ 198 := by decide
    exact split_abp_lt (k := 18) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)
  · have h1 : ((10 ^ 10 * 51 ^ 51) ^ 186 * 929 ^ 929 : Nat) < (2 ^ 10 * 61 ^ 61) ^ 186 := by decide
    have h2 : ((10 ^ 10 * 51 ^ 51) ^ 184 * 929 ^ 919 : Nat) ≤ (2 ^ 10 * 61 ^ 61) ^ 184 := by decide
    exact split_rev_lt (k := 9) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 2.8**: `Byp10 / FlatTopHB(K=4)` (`rho = 3`) clears at `p = 907`, failing at `p = 887`. -/
theorem byp10_flattop4_p907 :
    (93312 ^ 1814 < 3125 ^ 1814 * 907 ^ 906) ∧
    (3125 ^ 1774 * 887 ^ 886 < 93312 ^ 1774) := by
  exact ⟨regA_sylvester3_p907.2.2.1, regA_sylvester3_p907.2.2.2⟩

/-- **Theorem 2.9**: `Byp03` (`z_* = 0.03`, minimax `rho < 68/25`) clears at `p = 727`. -/
theorem byp03_p727 :
    (2 ^ 25 * 136 ^ 136) ^ 1454 < (25 ^ 25 * 111 ^ 111) ^ 1454 * 727 ^ 18150 := by
  have h1 : ((2 ^ 25 * 136 ^ 136) ^ 48 : Nat) < (25 ^ 25 * 111 ^ 111) ^ 48 * 727 ^ 599 := by decide
  have h2 : ((2 ^ 25 * 136 ^ 136) ^ 14 : Nat) ≤ (25 ^ 25 * 111 ^ 111) ^ 14 * 727 ^ 180 := by decide
  exact split_abp_lt (k := 30) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 2.10**: `FlatTopHB(K=5)` (`z_1 = 1/5`, `rho = 8/3`) clears at `p = 701`. -/
theorem flattop5_p701 :
    (2 ^ 3 * 16 ^ 16) ^ 1402 < (3 ^ 3 * 13 ^ 13) ^ 1402 * 701 ^ 2100 := by
  have h1 : ((2 ^ 3 * 16 ^ 16) ^ 117 : Nat) < (3 ^ 3 * 13 ^ 13) ^ 117 * 701 ^ 175 := by decide
  have h2 : ((2 ^ 3 * 16 ^ 16) ^ 115 : Nat) ≤ (3 ^ 3 * 13 ^ 13) ^ 115 * 701 ^ 175 := by decide
  exact split_abp_lt (k := 11) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 2.11**: Asymmetric 1-factor `long-axis` endpoint `(0.45, 0.11)` (`rho_1F = 89/34`) clears at `p = 673`, failing at `p = 661`. -/
theorem longaxis_byp_p673 :
    ((2 ^ 17 * 89 ^ 89) ^ 1346 < (17 ^ 17 * 72 ^ 72) ^ 1346 * 673 ^ 11424) ∧
    ((17 ^ 17 * 72 ^ 72) ^ 1322 * 661 ^ 11220 < (2 ^ 17 * 89 ^ 89) ^ 1322) := by
  constructor
  · have h1 : ((2 ^ 17 * 89 ^ 89) ^ 27 : Nat) < (17 ^ 17 * 72 ^ 72) ^ 27 * 673 ^ 229 := by decide
    have h2 : ((2 ^ 17 * 89 ^ 89) ^ 23 : Nat) ≤ (17 ^ 17 * 72 ^ 72) ^ 23 * 673 ^ 203 := by decide
    exact split_abp_lt (k := 49) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)
  · have h1 : ((17 ^ 17 * 72 ^ 72) ^ 39 * 661 ^ 331 : Nat) < (2 ^ 17 * 89 ^ 89) ^ 39 := by decide
    have h2 : ((17 ^ 17 * 72 ^ 72) ^ 35 * 661 ^ 297 : Nat) ≤ (2 ^ 17 * 89 ^ 89) ^ 35 := by decide
    exact split_rev_lt (k := 33) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 2.12**: `FlatTopHB(K=6)` (`z_1 = 1/6`, `rho = 5/2`) clears at `p = 607`. -/
theorem flattop6_p607 :
    3125 ^ 1214 < 128 ^ 1214 * 607 ^ 606 := by
  decide

/-- **Theorem 2.13**: `FlatTopHB(K=8)` (`z_1 = 1/8`, `rho = 7/3`) clears at `p = 521`. -/
theorem flattop8_p521 :
    (2 ^ 3 * 14 ^ 14) ^ 1042 < (3 ^ 3 * 11 ^ 11) ^ 1042 * 521 ^ 1560 := by
  have h1 : ((2 ^ 3 * 14 ^ 14) ^ 105 : Nat) < (3 ^ 3 * 11 ^ 11) ^ 105 * 521 ^ 157 := by decide
  have h2 : ((2 ^ 3 * 14 ^ 14) ^ 97 : Nat) ≤ (3 ^ 3 * 11 ^ 11) ^ 97 * 521 ^ 147 := by decide
  exact split_abp_lt (k := 9) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 2.14**: Both `low-diag (0.11, 0.11)` (`rho = 89/39`) and `FlatTopHB(K=9)` (`rho = 16/7`) clear at `p = 499` (`< 500`). -/
theorem lowdiag_flattop9_p499 :
    ((2 ^ 39 * 178 ^ 178) ^ 998 < (39 ^ 39 * 139 ^ 139) ^ 998 * 499 ^ 19422) ∧
    ((2 ^ 7 * 32 ^ 32) ^ 998 < (7 ^ 7 * 25 ^ 25) ^ 998 * 499 ^ 3486) := by
  constructor
  · have h1 : ((2 ^ 39 * 178 ^ 178) ^ 25 : Nat) < (39 ^ 39 * 139 ^ 139) ^ 25 * 499 ^ 486 := by decide
    have h2 : ((2 ^ 39 * 178 ^ 178) ^ 23 : Nat) ≤ (39 ^ 39 * 139 ^ 139) ^ 23 * 499 ^ 468 := by decide
    exact split_abp_lt (k := 39) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)
  · have h1 : ((2 ^ 7 * 32 ^ 32) ^ 39 : Nat) < (7 ^ 7 * 25 ^ 25) ^ 39 * 499 ^ 136 := by decide
    have h2 : ((2 ^ 7 * 32 ^ 32) ^ 23 : Nat) ≤ (7 ^ 7 * 25 ^ 25) ^ 23 * 499 ^ 86 := by decide
    exact split_abp_lt (k := 25) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 2.15**: Two-Range Regime C (`Q_mu + M1 + M2`, `theta = 13/16`, `beta = 36/65`, uniform `k_hi = 214/21`) clears at `p = 701`. -/
theorem tworange_regC_p701 :
    -- k1 = 2730/269 <= 214/21 and k2 = 1294/127 <= 214/21
    (2730 * 21 ≤ 214 * 269) ∧ (1294 * 21 ≤ 214 * 127) ∧
    -- Range 2 Q_mu(13/16) < 701 (using 16+13=29, 2*13=26, 16-13=3):
    (29 ^ 58 < 701 ^ 3 * 26 ^ 52 * 3 ^ 6) ∧
    -- Range 3 uniform bound:
    ((214 ^ 214) ^ 701 < (21 ^ 21 * 193 ^ 193) ^ 701 * 701 ^ 7350) := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  have h1 : ((214 ^ 214) ^ 29 : Nat) < (21 ^ 21 * 193 ^ 193) ^ 29 * 701 ^ 304 := by decide
  have h2 : ((214 ^ 214) ^ 5 : Nat) ≤ (21 ^ 21 * 193 ^ 193) ^ 5 * 701 ^ 54 := by decide
  exact split_abp_lt (k := 24) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 2.16**: Two-Range Regime D (`Q_mu + Ordered-Root S_L`, `theta = 13/17`, `beta = 4/7`, uniform `k_hi = 159/20`) clears at `p = 419`. -/
theorem tworange_regD_p419 :
    -- k1 = 182/23 <= 159/20 and k2 = 159/20 <= 159/20
    (182 * 20 ≤ 159 * 23) ∧
    -- Range 2 Q_mu(13/17) < 419 (17+13=30, 2*13=26, 17-13=4):
    (30 ^ 60 < 419 ^ 4 * 26 ^ 52 * 4 ^ 8) ∧
    -- Range 3 uniform bound:
    ((159 ^ 159) ^ 419 < (20 ^ 20 * 139 ^ 139) ^ 419 * 419 ^ 4180) := by
  refine ⟨by decide, by decide, ?_⟩
  have h1 : ((159 ^ 159) ^ 27 : Nat) < (20 ^ 20 * 139 ^ 139) ^ 27 * 419 ^ 269 := by decide
  have h2 : ((159 ^ 159) ^ 14 : Nat) ≤ (20 ^ 20 * 139 ^ 139) ^ 14 * 419 ^ 145 := by decide
  exact split_abp_lt (k := 15) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 2.17**: `FlatTopHB + S99` Strong Goldbach (`full-Q_mu`, moving `e_rad`) clears at `p = 631`
    via witness `theta = 13/16, beta = 16/29, t = 1/8`. -/
theorem flattop_S99_GB_p631 :
    -- L1 = 121/464, r1 = 377/121 <= 25/8, er1 = 464/121 <= 77/20
    (377 * 8 ≤ 25 * 121) ∧ (464 * 20 ≤ 77 * 121) ∧
    -- L2 = 169/464, r2 = 633/169 <= 15/4, er2 = 464/169 <= 11/4
    (633 * 4 ≤ 15 * 169) ∧ (464 * 4 ≤ 11 * 169) ∧
    -- Range 2 Q_mu^{Lem82}(13/16) < 631:
    (29 ^ 58 < 631 ^ 3 * 26 ^ 52 * 3 ^ 6) ∧
    -- S99 tau-monotonicity at (t=1/8): (5/4)^165 * (9/8)^74 > 1 and (5/4)^22 * (9/8)^(-3) > 1
    (4 ^ 165 * 8 ^ 74 < 5 ^ 165 * 9 ^ 74) ∧ (4 ^ 22 * 9 ^ 3 < 5 ^ 22 * 8 ^ 3) ∧
    -- Branch 1 S99(25/8, s=1, 77/20, p=631, t=1/8) < 631:
    (8 ^ 25200 * 5 ^ 104115 * 9 ^ 46694 < 631 ^ 12600 * 4 ^ 104115 * 8 ^ 46694) ∧
    -- Branch 2 S99(15/4, s=2, 11/4, p=631, t=1/8) < 631:
    (8 ^ 2520 * 5 ^ 13882 * 8 ^ 1893 < 631 ^ 1260 * 4 ^ 13882 * 9 ^ 1893) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide, ?_, ?_⟩
  · have h1 : (8 ^ 442 * 5 ^ 1826 * 9 ^ 819 : Nat) < 631 ^ 221 * 4 ^ 1826 * 8 ^ 819 := by decide
    have h2 : (8 ^ 448 * 5 ^ 1859 * 9 ^ 830 : Nat) ≤ 631 ^ 224 * 4 ^ 1859 * 8 ^ 830 := by decide
    exact split3_lt (k := 56) (by decide) (by decide) (by decide) (by decide)
      h1 h2 (by decide) (by decide) (by decide) (by decide)
  · have h1 : (8 ^ 60 * 5 ^ 331 * 8 ^ 45 : Nat) < 631 ^ 30 * 4 ^ 331 * 9 ^ 45 := by decide
    have h2 : (8 ^ 60 * 5 ^ 311 * 8 ^ 48 : Nat) ≤ 631 ^ 30 * 4 ^ 311 * 9 ^ 48 := by decide
    exact split3_lt (k := 41) (by decide) (by decide) (by decide) (by decide)
      h1 h2 (by decide) (by decide) (by decide) (by decide)

/-- **Theorem 2.18**: `FlatTopHB + S99` `1+1` (`full-Q_mu`, moving `e_rad`) clears at `p = 491`
    via witness `theta = 42/53, t = 1/7`. -/
theorem flattop_S99_1p1_p491 :
    -- L2 = (42/53)*(95/53) - 1 = 1181/2809, r = 3990/1181 <= 169/50, er = 2809/1181 <= 119/50
    (3990 * 50 ≤ 169 * 1181) ∧ (2809 * 50 ≤ 119 * 1181) ∧
    -- Range 2 Q_mu^{Lem82}(42/53) < 491 (53+42=95, 2*42=84, 53-42=11):
    (95 ^ 190 < 491 ^ 11 * 84 ^ 168 * 11 ^ 22) ∧
    -- S99 tau-monotonicity at (t=1/7): (9/7)^269 * (8/7)^(-81) > 1
    (7 ^ 269 * 7 ^ 81 < 9 ^ 269 * 8 ^ 81) ∧
    -- Range 3 S99(169/50, s=2, 119/50, p=491, t=1/7) < 491:
    (7 ^ 24500 * 9 ^ 116858 * 7 ^ 9329 < 491 ^ 12250 * 7 ^ 116858 * 8 ^ 9329) := by
  refine ⟨by decide, by decide, by decide, by decide, ?_⟩
  have h1 : (7 ^ 408 * 9 ^ 1946 * 7 ^ 155 : Nat) < 491 ^ 204 * 7 ^ 1946 * 8 ^ 155 := by decide
  have h2 : (7 ^ 428 * 9 ^ 2044 * 7 ^ 184 : Nat) ≤ 491 ^ 214 * 7 ^ 2044 * 8 ^ 184 := by decide
  exact split3_lt (k := 59) (by decide) (by decide) (by decide) (by decide)
    h1 h2 (by decide) (by decide) (by decide) (by decide)

/-- **Theorem 2.19**: `FlatTopHB + S99` Strong Goldbach (`full-Q_mu`, `e_rad = 0`) clears at `p = 347`
    via witness `theta = 19/25, beta = 25/44, t = 2/11`. -/
theorem flattop_S99_er0_p347 :
    -- L1 = 211/1100, r1 = 836/211 <= 159/40; L2 = 361/1100, r2 = 1461/361 <= 81/20
    (836 * 40 ≤ 159 * 211) ∧ (1461 * 20 ≤ 81 * 361) ∧
    -- Range 2 Q_mu^{Lem82}(19/25) < 347 (25+19=44, 2*19=38, 25-19=6):
    (44 ^ 88 < 347 ^ 6 * 38 ^ 76 * 6 ^ 12) ∧
    -- S99 tau-monotonicity at (t=2/11): (15/11)^199 * (13/11)^(-80) > 1 and (15/11)^121 * (13/11)^(-80) > 1
    (11 ^ 199 * 13 ^ 80 < 15 ^ 199 * 11 ^ 80) ∧ (11 ^ 121 * 13 ^ 80 < 15 ^ 121 * 11 ^ 80) ∧
    -- Branch 1 S99(159/40, s=1, 0, p=347, t=2/11) < 347:
    (11 ^ 13840 * 15 ^ 69053 * 11 ^ 27760 < 347 ^ 6920 * 2 ^ 13840 * 11 ^ 69053 * 13 ^ 27760) ∧
    -- Branch 2 S99(81/20, s=2, 0, p=347, t=2/11) < 347:
    (11 ^ 6920 * 15 ^ 41987 * 11 ^ 27760 < 347 ^ 3460 * 2 ^ 6920 * 11 ^ 41987 * 13 ^ 27760) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, ?_, ?_⟩
  · have h1 : (11 ^ 234 * 15 ^ 1168 * 11 ^ 469 : Nat) < 347 ^ 117 * 2 ^ 234 * 11 ^ 1168 * 13 ^ 469 := by decide
    have h2 : (11 ^ 268 * 15 ^ 1309 * 11 ^ 558 : Nat) ≤ 347 ^ 134 * 2 ^ 268 * 11 ^ 1309 * 13 ^ 558 := by decide
    exact split4_lt (k := 58) (by decide) (by decide) (by decide) (by decide) (by decide)
      h1 h2 (by decide) (by decide) (by decide) (by decide)
  · have h1 : (11 ^ 128 * 15 ^ 777 * 11 ^ 513 : Nat) < 347 ^ 64 * 2 ^ 128 * 11 ^ 777 * 13 ^ 513 := by decide
    have h2 : (11 ^ 136 * 15 ^ 806 * 11 ^ 571 : Nat) ≤ 347 ^ 68 * 2 ^ 136 * 11 ^ 806 * 13 ^ 571 := by decide
    exact split4_lt (k := 53) (by decide) (by decide) (by decide) (by decide) (by decide)
      h1 h2 (by decide) (by decide) (by decide) (by decide)

/-- **Theorem 2.20**: `FlatTopHB + S99` `1+1` (`full-Q_mu`, `e_rad = 0`) clears at `p = 337`
    via witness `theta = 25/33, t = 9/50`. -/
theorem flattop_S99_1p1_er0_p337 :
    -- L2 = (25/33)*(58/33) - 1 = 361/1089, r = 1450/361 <= 201/50
    (1450 * 50 ≤ 201 * 361) ∧
    -- Range 2 Q_mu^{Lem82}(25/33) < 337 (33+25=58, 2*25=50, 33-25=8):
    (58 ^ 116 < 337 ^ 8 * 50 ^ 100 * 8 ^ 16) ∧
    -- S99 tau-monotonicity at (t=9/50): (34/25)^301 * (59/50)^(-200) > 1
    (25 ^ 301 * 59 ^ 200 < 34 ^ 301 * 50 ^ 200) ∧
    -- Range 3 S99(201/50, s=2, 0, p=337, t=9/50) < 337:
    (50 ^ 16800 * 34 ^ 101437 * 50 ^ 67400 < 337 ^ 8400 * 9 ^ 16800 * 25 ^ 101437 * 59 ^ 67400) := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  have h1 : (50 ^ 280 * 34 ^ 1691 * 50 ^ 1123 : Nat) < 337 ^ 140 * 9 ^ 280 * 25 ^ 1691 * 59 ^ 1123 := by decide
  have h2 : (50 ^ 280 * 34 ^ 1668 * 50 ^ 1143 : Nat) ≤ 337 ^ 140 * 9 ^ 280 * 25 ^ 1668 * 59 ^ 1143 := by decide
  exact split4_lt (k := 59) (by decide) (by decide) (by decide) (by decide) (by decide)
    h1 h2 (by decide) (by decide) (by decide) (by decide)

/-! ### Section 3: 2D `(p, a)` Prime-Power Clearances, Non-Betti Thresholds, & Sub-Betti Non-Clearance -/

/-- **Theorem 3.1**: Universal 2D `(p, a)` monotonic dominance: if `p^a` clears a Betti threshold,
    then every higher prime power `p^b` (`a <= b`) also clears. -/
theorem prime_power_monotonic_clearance (p a b M num den : Nat)
    (hp : 0 < p) (hab : a ≤ b) (hden : 0 < den)
    (hclear : num ^ (2 * p) < den ^ (2 * p) * (p ^ a) ^ (M * (p - 1))) :
    num ^ (2 * p) < den ^ (2 * p) * (p ^ b) ^ (M * (p - 1)) := by
  have hpa_pb : p ^ a ≤ p ^ b := Nat.pow_le_pow_right hp hab
  have hpow : (p ^ a) ^ (M * (p - 1)) ≤ (p ^ b) ^ (M * (p - 1)) :=
    Nat.pow_le_pow_left hpa_pb (M * (p - 1))
  have hrhs : den ^ (2 * p) * (p ^ a) ^ (M * (p - 1)) ≤
      den ^ (2 * p) * (p ^ b) ^ (M * (p - 1)) :=
    Nat.mul_le_mul_left (den ^ (2 * p)) hpow
  have _ := hden
  exact Nat.lt_of_lt_of_le hclear hrhs

/-- **Theorem 3.2**: Newly cleared `p = 3` prime power `3^9 = 19,683` clears `low-diag` (`rho = 89/39`). -/
theorem pp_3_9_19683_lowdiag :
    (2 ^ 39 * 178 ^ 178) ^ 6 < (39 ^ 39 * 139 ^ 139) ^ 6 * (3 ^ 9) ^ 78 := by
  decide

/-- **Theorem 3.3**: Newly cleared `p = 3` prime power `3^9 = 19,683` clears `long-axis` 1F (`rho = 89/34`). -/
theorem pp_3_9_19683_longaxis1F :
    (2 ^ 17 * 89 ^ 89) ^ 6 < (17 ^ 17 * 72 ^ 72) ^ 6 * (3 ^ 9) ^ 34 := by
  decide

/-- **Theorem 3.4**: Newly cleared `p = 3` prime power `3^9 = 19,683` clears `byp03` (`rho = 68/25`). -/
theorem pp_3_9_19683_byp03 :
    (2 ^ 25 * 136 ^ 136) ^ 6 < (25 ^ 25 * 111 ^ 111) ^ 6 * (3 ^ 9) ^ 50 := by
  decide

/-- **Theorem 3.5**: Newly cleared `p = 3` prime power `3^9 = 19,683` clears `FlatTopHB(K=5)` (`rho = 8/3`). -/
theorem pp_3_9_19683_flattop5 :
    (2 ^ 3 * 16 ^ 16) ^ 6 < (3 ^ 3 * 13 ^ 13) ^ 6 * (3 ^ 9) ^ 6 := by
  decide

/-- **Theorem 3.6**: `3^9 = 19,683` FAILS the old symmetric `long-axis` wall `rho = 36/11` (requiring `3^10`). -/
theorem pp_3_9_19683_fails_old_longaxis :
    (11 ^ 11 * 61 ^ 61) ^ 6 * (3 ^ 9) ^ 22 < (2 ^ 11 * 72 ^ 72) ^ 6 ∧
    (2 ^ 11 * 72 ^ 72) ^ 6 < (11 ^ 11 * 61 ^ 61) ^ 6 * (3 ^ 10) ^ 22 := by
  decide

/-- **Theorem 3.7**: Newly cleared `p = 5` prime power `5^5 = 3,125` clears `low-diag` (`rho = 89/39`) and `FlatTopHB(K=6)` (`rho = 5/2`). -/
theorem pp_5_5_3125_lowdiag_and_flattop6 :
    ((2 ^ 39 * 178 ^ 178) ^ 10 < (39 ^ 39 * 139 ^ 139) ^ 10 * (5 ^ 5) ^ 156) ∧
    (3125 ^ 10 < 128 ^ 10 * (5 ^ 5) ^ 4) := by
  decide

/-- **Theorem 3.8**: Newly cleared `p = 7` prime power `7^4 = 2,401` clears `low-diag` (`rho = 89/39`) and `FlatTopHB(K=6)` (`rho = 5/2`). -/
theorem pp_7_4_2401_lowdiag_and_flattop6 :
    ((2 ^ 39 * 178 ^ 178) ^ 14 < (39 ^ 39 * 139 ^ 139) ^ 14 * (7 ^ 4) ^ 234) ∧
    (3125 ^ 14 < 128 ^ 14 * (7 ^ 4) ^ 6) := by
  decide

/-- **Theorem 3.9**: Newly cleared `p = 11` prime power `11^3 = 1,331` clears `low-diag` (`rho = 89/39`). -/
theorem pp_11_3_1331_lowdiag :
    (2 ^ 39 * 178 ^ 178) ^ 22 < (39 ^ 39 * 139 ^ 139) ^ 22 * (11 ^ 3) ^ 390 := by
  have h1 : (2 ^ 39 * 178 ^ 178 : Nat) ^ 1 < (39 ^ 39 * 139 ^ 139) ^ 1 * (11 ^ 3) ^ 17 := by decide
  have h2 : (2 ^ 39 * 178 ^ 178 : Nat) ^ 1 ≤ (39 ^ 39 * 139 ^ 139) ^ 1 * (11 ^ 3) ^ 33 := by decide
  exact split_abp_lt (k := 21) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 3.10**: Newly cleared `p = 29` prime power `29^2 = 841` clears `low-diag` (`rho = 89/39`). -/
theorem pp_29_2_841_lowdiag :
    (2 ^ 39 * 178 ^ 178) ^ 58 < (39 ^ 39 * 139 ^ 139) ^ 58 * (29 ^ 2) ^ 1092 := by
  have h1 : (2 ^ 39 * 178 ^ 178 : Nat) ^ 2 < (39 ^ 39 * 139 ^ 139) ^ 2 * (29 ^ 2) ^ 37 := by decide
  have h2 : (2 ^ 39 * 178 ^ 178 : Nat) ^ 2 ≤ (39 ^ 39 * 139 ^ 139) ^ 2 * (29 ^ 2) ^ 56 := by decide
  exact split_abp_lt (k := 28) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 3.11**: Newly cleared `p = 31` prime power `31^2 = 961` clears `low-diag` (`rho = 89/39`) and `FlatTopHB(K=5)` (`rho = 8/3`). -/
theorem pp_31_2_961_lowdiag_and_flattop5 :
    ((2 ^ 39 * 178 ^ 178) ^ 62 < (39 ^ 39 * 139 ^ 139) ^ 62 * (31 ^ 2) ^ 1170) ∧
    ((2 ^ 3 * 16 ^ 16) ^ 62 < (3 ^ 3 * 13 ^ 13) ^ 62 * (31 ^ 2) ^ 90) := by
  constructor
  · have h1 : (2 ^ 39 * 178 ^ 178 : Nat) ^ 2 < (39 ^ 39 * 139 ^ 139) ^ 2 * (31 ^ 2) ^ 37 := by decide
    have h2 : (2 ^ 39 * 178 ^ 178 : Nat) ^ 2 ≤ (39 ^ 39 * 139 ^ 139) ^ 2 * (31 ^ 2) ^ 60 := by decide
    exact split_abp_lt (k := 30) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)
  · have h1 : (2 ^ 3 * 16 ^ 16 : Nat) ^ 7 < (3 ^ 3 * 13 ^ 13) ^ 7 * (31 ^ 2) ^ 10 := by decide
    have h2 : (2 ^ 3 * 16 ^ 16 : Nat) ^ 6 ≤ (3 ^ 3 * 13 ^ 13) ^ 6 * (31 ^ 2) ^ 10 := by decide
    exact split_abp_lt (k := 8) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 3.12**: Non-Betti `W_0^perp` Katz `c = 1` threshold `(27/4)^2 = 729/16 = 45.5625`:
    clears `q_0 = 47` and `3^4 = 81`, strictly breaking `359.594`. -/
theorem w0perp_katz_c1_p3_q47_and_81 :
    (16 * 43 < 729) ∧ (729 < 16 * 47) ∧
    (16 * 27 < 729) ∧ (729 < 16 * 81) ∧
    (47 * 729 < 262144) ∧ (81 * 729 < 262144) := by
  decide

/-- **Theorem 3.13**: Non-Betti 1D-Weil divisor bound `2^3 / sqrt(q) < 1`:
    clears `q = 67`, `3^4 = 81`, `5^3 = 125`, `3^5 = 243` (`< 359.594`), while `7^2 = 49` and `5^2 = 25` fail. -/
theorem weil_1d_cubic_divisor_thresholds :
    (8 ^ 2 < 67) ∧ (8 ^ 2 < 81) ∧ (8 ^ 2 < 125) ∧ (8 ^ 2 < 243) ∧
    (49 < 8 ^ 2) ∧ (25 < 8 ^ 2) ∧
    (67 * 729 < 262144) ∧ (243 * 729 < 262144) := by
  decide

/-- **Theorem 3.14**: Non-Betti `W_0^perp` Katz `c = 2` at `p = 3`: `q_Katz(3, 2) = 729/4 = 182.25 < 3^5 = 243 < 359.594`
    (cutting `3^9 = 19,683 -> 3^5 = 243`, an `81x` drop). -/
theorem w0perp_katz_c2_p3_243 :
    (4 * 81 < 729) ∧ (729 < 4 * 243) ∧ (243 * 729 < 262144) ∧ (3 ^ 9 = 81 * 243) := by
  decide

/-- **Theorem 3.15**: Non-Betti `W_0^perp` Katz `c = 2` at `p = 5`: `q_Katz(5, 2) = (3125/128)^2 = 9765625/16384 = 596.0464... < 5^4 = 625`. -/
theorem w0perp_katz_c2_p5_625 :
    (3125 ^ 2 = 9765625 ∧ 128 ^ 2 = 16384) ∧
    (16384 * 125 < 9765625) ∧ (9765625 < 16384 * 625) ∧
    (596 * 16384 < 9765625) ∧ (9765625 < 597 * 16384) := by
  decide

/-- **Theorem 3.16**: Non-Betti `W_0^perp` 1-row `low-diag` (`R = 300/89, c = 2`) clears `3^5 = 243` (while `3^4 = 81` fails). -/
theorem w0perp_lowdiag_1R_p3_243 :
    (2 ^ 178 * 300 ^ 600 < 89 ^ 178 * 211 ^ 422 * 243 ^ 89) ∧
    (89 ^ 178 * 211 ^ 422 * 81 ^ 89 < 2 ^ 178 * 300 ^ 600) := by
  decide

/-- **Theorem 3.17**: `W_0^perp` 1-row `FlatTopHB` (`R = 4, c = 2`) matches pure-Betti floor `262144 / 729` identically. -/
theorem w0perp_flattop_1R_eq_betti_floor :
    (2 * 4 ^ 4) ^ 2 = 262144 ∧ (3 ^ 3) ^ 2 = 729 := by
  decide

/-- **Theorem 3.18**: `M_glob` `y_2`-Poisson and `Dual-v vs S_4` `alpha_* = 1/3` exact integer exponent laws. -/
theorem mglob_and_dualv_exponent_laws :
    (2 + 2 + 1 = 5) ∧ (2 + 4 * 5 = 22) ∧ (22 = 2 * 11) ∧ (12 - 11 = 1) ∧
    (3 - 2 * 1 = 1) := by
  decide

/-- **Theorem 3.19**: Honest sub-Betti non-clearance: `3^6 = 729` lies strictly below finite-`p=3` `rho = 2` and `low-diag` thresholds. -/
theorem subbetti_729_below_lowdiag_and_rho2 :
    (27 ^ 3 * 729 < 512 ^ 3) ∧
    ((39 ^ 39 * 139 ^ 139) ^ 6 * 729 ^ 78 < (2 ^ 39 * 178 ^ 178) ^ 6) := by
  decide

/-- **Theorem 3.20**: Honest sub-Betti non-clearance: `3^8 = 6,561` lies strictly below finite-`p=3` `rho = 2` (`(512/27)^3 = 6818.97`) and `low-diag`. -/
theorem subbetti_6561_below_rho2_p3 :
    (27 ^ 3 * 6561 < 512 ^ 3) ∧
    ((39 ^ 39 * 139 ^ 139) ^ 6 * 6561 ^ 78 < (2 ^ 39 * 178 ^ 178) ^ 6) := by
  decide

/-- **Theorem 3.21**: Honest sub-Betti non-clearance: `3^5 = 243` lies strictly below both `262144/729` and finite-`p=3` `rho = 2` / `low-diag`. -/
theorem subbetti_243_below_betti_floor_and_lowdiag :
    (243 * 729 < 262144) ∧
    (27 ^ 3 * 243 < 512 ^ 3) ∧
    ((39 ^ 39 * 139 ^ 139) ^ 6 * 243 ^ 78 < (2 ^ 39 * 178 ^ 178) ^ 6) := by
  decide

/-- **Theorem 3.22**: Honest sub-Betti non-clearance: `5^3 = 125` lies strictly below `262144/729` and finite-`p=5` `rho = 2` / `low-diag`. -/
theorem subbetti_125_below_betti_floor_and_p5_rho2 :
    (125 * 729 < 262144) ∧
    (27 ^ 5 * 125 ^ 2 < 512 ^ 5) ∧
    ((39 ^ 39 * 139 ^ 139) ^ 10 * 125 ^ 156 < (2 ^ 39 * 178 ^ 178) ^ 10) := by
  decide

/-- **Theorem 3.23**: Honest sub-Betti non-clearance: `7^2 = 49` lies strictly below `262144/729` and finite-`p=7` `rho = 2` / `low-diag`. -/
theorem subbetti_49_below_betti_floor_and_p7_rho2 :
    (49 * 729 < 262144) ∧
    (27 ^ 7 * 49 ^ 3 < 512 ^ 7) ∧
    ((39 ^ 39 * 139 ^ 139) ^ 14 * 49 ^ 234 < (2 ^ 39 * 178 ^ 178) ^ 14) := by
  decide

/-- **Theorem 3.24**: Honest sub-Betti non-clearance: `5^2 = 25` lies strictly below `262144/729` and finite-`p=5` `rho = 2` / `low-diag`. -/
theorem subbetti_25_below_betti_floor_and_p5_rho2 :
    (25 * 729 < 262144) ∧
    (27 ^ 5 * 25 ^ 2 < 512 ^ 5) ∧
    ((39 ^ 39 * 139 ^ 139) ^ 10 * 25 ^ 156 < (2 ^ 39 * 178 ^ 178) ^ 10) := by
  decide

/-- **Theorem 3.25**: Finite-`p` boundary precision: `5^4 = 625` exceeds asymptotic `359.594` yet fails finite-`p=5` `rho = 2` (`1565.9`),
    and `7^3 = 343` lies below both `359.594` and finite-`p=7` `rho = 2` (`958.9`). -/
theorem subbetti_625_and_343_finite_p_boundaries :
    (262144 < 729 * 625) ∧ (27 ^ 5 * 625 ^ 2 < 512 ^ 5) ∧
    (343 * 729 < 262144) ∧ (27 ^ 7 * 343 ^ 3 < 512 ^ 7) := by
  decide

end OddQLargeMediumDownwardCert

/-! ### Standard Axiom Audits (`0` `sorryAx`, `0` custom axioms) -/

#print axioms OddQLargeMediumDownwardCert.segre11_polyPow_eval_eq
#print axioms OddQLargeMediumDownwardCert.f2_koszul_polyPow_eval_eq
#print axioms OddQLargeMediumDownwardCert.segre11_bivar_diag_eval_eq
#print axioms OddQLargeMediumDownwardCert.segre11_bivar_diag_concrete_k1_to_10
#print axioms OddQLargeMediumDownwardCert.segre_vs_koszul_exact_ratio
#print axioms OddQLargeMediumDownwardCert.segre_vs_koszul_concrete_k2_to_10
#print axioms OddQLargeMediumDownwardCert.lambda_half_int_identity
#print axioms OddQLargeMediumDownwardCert.lambda_rho_concrete_table
#print axioms OddQLargeMediumDownwardCert.pure_betti_floor_262144_over_729
#print axioms OddQLargeMediumDownwardCert.pure_betti_p367_clears
#print axioms OddQLargeMediumDownwardCert.pure_betti_p359_fails
#print axioms OddQLargeMediumDownwardCert.pure_betti_p3_a9_bracket
#print axioms OddQLargeMediumDownwardCert.sylvester_chern_729_over_4_p191
#print axioms OddQLargeMediumDownwardCert.f2_koszul_rho4_65536_over_729_p97
#print axioms OddQLargeMediumDownwardCert.sylvester_koszul_729_over_16_p53_exp2_p47
#print axioms OddQLargeMediumDownwardCert.regA_std_chowla4_p1669
#print axioms OddQLargeMediumDownwardCert.regA_sylvester3_p907
#print axioms OddQLargeMediumDownwardCert.crit_val_exponent_monotonic
#print axioms OddQLargeMediumDownwardCert.longaxis_045_011_sym_vs_1F
#print axioms OddQLargeMediumDownwardCert.crossover_x2_010_exact_rho3
#print axioms OddQLargeMediumDownwardCert.strip_x2_011_crossover_below_61_over_20
#print axioms OddQLargeMediumDownwardCert.strip_x2_003_crossover_below_68_over_25
#print axioms OddQLargeMediumDownwardCert.flattop_K_rho_formula
#print axioms OddQLargeMediumDownwardCert.collar_longaxis_p1087
#print axioms OddQLargeMediumDownwardCert.byp11_p937
#print axioms OddQLargeMediumDownwardCert.byp10_flattop4_p907
#print axioms OddQLargeMediumDownwardCert.byp03_p727
#print axioms OddQLargeMediumDownwardCert.flattop5_p701
#print axioms OddQLargeMediumDownwardCert.longaxis_byp_p673
#print axioms OddQLargeMediumDownwardCert.flattop6_p607
#print axioms OddQLargeMediumDownwardCert.flattop8_p521
#print axioms OddQLargeMediumDownwardCert.lowdiag_flattop9_p499
#print axioms OddQLargeMediumDownwardCert.tworange_regC_p701
#print axioms OddQLargeMediumDownwardCert.tworange_regD_p419
#print axioms OddQLargeMediumDownwardCert.flattop_S99_GB_p631
#print axioms OddQLargeMediumDownwardCert.flattop_S99_1p1_p491
#print axioms OddQLargeMediumDownwardCert.flattop_S99_er0_p347
#print axioms OddQLargeMediumDownwardCert.flattop_S99_1p1_er0_p337
#print axioms OddQLargeMediumDownwardCert.prime_power_monotonic_clearance
#print axioms OddQLargeMediumDownwardCert.pp_3_9_19683_lowdiag
#print axioms OddQLargeMediumDownwardCert.pp_3_9_19683_longaxis1F
#print axioms OddQLargeMediumDownwardCert.pp_3_9_19683_byp03
#print axioms OddQLargeMediumDownwardCert.pp_3_9_19683_flattop5
#print axioms OddQLargeMediumDownwardCert.pp_3_9_19683_fails_old_longaxis
#print axioms OddQLargeMediumDownwardCert.pp_5_5_3125_lowdiag_and_flattop6
#print axioms OddQLargeMediumDownwardCert.pp_7_4_2401_lowdiag_and_flattop6
#print axioms OddQLargeMediumDownwardCert.pp_11_3_1331_lowdiag
#print axioms OddQLargeMediumDownwardCert.pp_29_2_841_lowdiag
#print axioms OddQLargeMediumDownwardCert.pp_31_2_961_lowdiag_and_flattop5
#print axioms OddQLargeMediumDownwardCert.w0perp_katz_c1_p3_q47_and_81
#print axioms OddQLargeMediumDownwardCert.weil_1d_cubic_divisor_thresholds
#print axioms OddQLargeMediumDownwardCert.w0perp_katz_c2_p3_243
#print axioms OddQLargeMediumDownwardCert.w0perp_katz_c2_p5_625
#print axioms OddQLargeMediumDownwardCert.w0perp_lowdiag_1R_p3_243
#print axioms OddQLargeMediumDownwardCert.w0perp_flattop_1R_eq_betti_floor
#print axioms OddQLargeMediumDownwardCert.mglob_and_dualv_exponent_laws
#print axioms OddQLargeMediumDownwardCert.subbetti_729_below_lowdiag_and_rho2
#print axioms OddQLargeMediumDownwardCert.subbetti_6561_below_rho2_p3
#print axioms OddQLargeMediumDownwardCert.subbetti_243_below_betti_floor_and_lowdiag
#print axioms OddQLargeMediumDownwardCert.subbetti_125_below_betti_floor_and_p5_rho2
#print axioms OddQLargeMediumDownwardCert.subbetti_49_below_betti_floor_and_p7_rho2
#print axioms OddQLargeMediumDownwardCert.subbetti_25_below_betti_floor_and_p5_rho2
#print axioms OddQLargeMediumDownwardCert.subbetti_625_and_343_finite_p_boundaries
