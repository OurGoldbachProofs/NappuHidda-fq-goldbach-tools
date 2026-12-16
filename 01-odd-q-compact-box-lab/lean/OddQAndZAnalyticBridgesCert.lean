-- Author: nap
/-
  OddQAndZAnalyticBridgesCert.lean — Standalone Lean 4.36.0 Certificate
  Author: nap

  Pure-Lean algebraic and analytic bridge certificate for the odd-characteristic
  compact-box and Z transfer program (`exp58`, `exp85`, `exp86`, `exp96`, `exp98`):

    Section 1 — Graded Convolution Algebra & Flat-Top Plateau Heath-Brown `R_tail == 0` (`exp98`):
      - General `K`-step iterated Heath-Brown algebraic identity over any commutative ring,
        plus explicit closed-form expansions for `K = 2, 3, 4, 5`.
      - Degree-graded additive Cauchy convolution `(f * g)(n)` (`ASeries R` on `Nat`) and
        multiplicative Dirichlet convolution `(f * g)(n)` (`DSeries R` on `n ≥ 1`), including
        equivalence to divisor sums `∑_{d ∣ n} f(d) g(n / d)`.
      - Flat-top plateau vanishing theorems:
        `(∀ d ≤ z1, E(d) = 0)` implies `E^{*K}(n) = 0` for all `n < K * (z1 + 1)`
        (additive / polynomial degree grading) and for all `1 ≤ n < (z1 + 1)^K`
        (multiplicative Dirichlet grading), forcing `R_tail(n) = 0` identically (`z1 = floor(n/K)`
        and `z1 = floor(N^{1/K})`).

    Section 2 — 8-Point Wick Diagonal/Off-Diagonal Identity & `CS_L4` Wiener-`L^1` Bound (`exp85`, `exp86`, `exp98`):
      - Discrete character orthogonality, Parseval 2nd-moment and 8-point-to-4-cycle identities
        over any finite abelian group `FinGroup G` with bicharacter `ψ`.
      - Exact 4-cycle Wick / off-diagonal decomposition `M4 = M4_Wick + M4_off` and
        three-pairing Inclusion-Exclusion identity `M4_Wick = 3 * M2^2 - 3 * U2_4 + T2_sum`,
        specializing to `T2_sum = |c(0)|^4` in odd-order groups (`F_3^n`) and
        `T2_sum = |c(0)|^4 + |c(L/2)|^4` in even cyclic groups `Z / (2m) Z`.
      - Conjugate-symmetry reality, universal Wick sandwich `3*M2^2 - 3*U2_4 ≤ M4_Wick ≤ 3*M2^2`,
        Cauchy–Schwarz Wiener-`L^1` bounds `(∑ |f̂|)^4 ≤ N_dom^2 * (∑ |f̂|^2)^2` and
        `CS_L4^2 = N_dom * M4`, kurtosis monotonicity, and exact `Rat` Step-6 closure thresholds.

    Section 3 — `D_{B2}` Non-Collision Welch-Floor & Dual-`v` CRT Orthogonal Decomposition (`exp58`, `exp96`):
      - `B_2` Sidon uniqueness implies injectivity and exact additive/difference energy
        `E_2(x) = 2 * M^2 - M` (zero off-diagonal excess), plus Parseval 4th-moment identity
        `∑_{ξ ≠ 0} |Ŵ(ξ)|^4 = N_dom * (2 * M^2 - M) - M^4` and sharp Welch floor
        `(N_dom - 1) * E_max ≥ M * (N_dom - M)` (saturating `M^2` at `N_dom = M^2`).
      - Concrete `Eisenstein` (`Z[ω]`) `Fin 3` character orthogonality witness and `decide`-verified
        `B_2` Sidon witnesses in `Fin 7` (`{0, 1, 3}`) and `Fin 3 × Fin 3` (`D_{B2}(k=1)`).
      - Dual-`v` Parseval orthogonality, coprime CRT modular injectivity, over-modulated CRT
        degree collapse `d_L - d_v ≤ d_u`, orthogonal dual-`v` Cauchy–Schwarz compression
        `|C|^2 ≤ q^{d_u} * IncohR_Diag`, and exact `Rat` Step-6 margin ledgers.

  Zero Mathlib imports; pure Lean 4.36.0 core only.
-/

namespace OddQAndZAnalyticBridgesCert

/-! ### Section 0: Self-Contained Ring, Order, Binomial, ComplexPair, & FinGroup Infrastructure -/

/-- Minimal commutative ring typeclass using pure Lean core operations. -/
class CommRing (R : Type u) extends
    Add R, Mul R, Neg R, Sub R, Zero R, One R, Pow R Nat, NatCast R where
  add_assoc : ∀ a b c : R, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : R, a + b = b + a
  zero_add : ∀ a : R, 0 + a = a
  add_left_neg : ∀ a : R, -a + a = 0
  sub_eq_add_neg : ∀ a b : R, a - b = a + -b
  mul_assoc : ∀ a b c : R, (a * b) * c = a * (b * c)
  mul_comm : ∀ a b : R, a * b = b * a
  one_mul : ∀ a : R, 1 * a = a
  left_distrib : ∀ a b c : R, a * (b + c) = a * b + a * c
  natCast_zero : (Nat.cast 0 : R) = 0
  natCast_succ : ∀ n : Nat, (Nat.cast (n + 1) : R) = (Nat.cast n : R) + 1
  pow_zero : ∀ a : R, a ^ 0 = 1
  pow_succ : ∀ (a : R) (n : Nat), a ^ (n + 1) = a ^ n * a

instance (priority := 50) instOfNatOfNatCast {R : Type u} [NatCast R] (n : Nat) :
    OfNat R (n + 2) :=
  ⟨Nat.cast (n + 2)⟩

instance (priority := 50) instAssocAdd {R : Type u} [CommRing R] :
    Std.Associative (α := R) (· + ·) := ⟨CommRing.add_assoc⟩

instance (priority := 50) instCommAdd {R : Type u} [CommRing R] :
    Std.Commutative (α := R) (· + ·) := ⟨CommRing.add_comm⟩

instance (priority := 50) instAssocMul {R : Type u} [CommRing R] :
    Std.Associative (α := R) (· * ·) := ⟨CommRing.mul_assoc⟩

instance (priority := 50) instCommMul {R : Type u} [CommRing R] :
    Std.Commutative (α := R) (· * ·) := ⟨CommRing.mul_comm⟩

/-- Minimal linearly ordered commutative ring typeclass. -/
class LinearOrderedCommRing (R : Type u) extends CommRing R, LE R where
  le_refl : ∀ a : R, a ≤ a
  le_trans : ∀ {a b c : R}, a ≤ b → b ≤ c → a ≤ c
  le_antisymm : ∀ {a b : R}, a ≤ b → b ≤ a → a = b
  le_total : ∀ a b : R, a ≤ b ∨ b ≤ a
  add_le_add_left : ∀ {a b : R}, a ≤ b → ∀ c : R, c + a ≤ c + b
  mul_nonneg : ∀ {a b : R}, 0 ≤ a → 0 ≤ b → 0 ≤ a * b

namespace RingOps

section CommRingLemmas

variable {R : Type u} [CommRing R]

theorem add_zero (a : R) : a + 0 = a := by
  rw [CommRing.add_comm, CommRing.zero_add]

theorem add_right_neg (a : R) : a + -a = 0 := by
  rw [CommRing.add_comm, CommRing.add_left_neg]

theorem add_left_cancel {a b c : R} (h : a + b = a + c) : b = c := by
  have h1 : -a + (a + b) = -a + (a + c) := congrArg (-a + ·) h
  rw [← CommRing.add_assoc, ← CommRing.add_assoc, CommRing.add_left_neg,
    CommRing.zero_add, CommRing.zero_add] at h1
  exact h1

theorem add_right_comm (a b c : R) : (a + b) + c = (a + c) + b := by
  rw [CommRing.add_assoc, CommRing.add_comm b c, ← CommRing.add_assoc]

theorem add_left_comm (a b c : R) : a + (b + c) = b + (a + c) := by
  rw [← CommRing.add_assoc, CommRing.add_comm a b, CommRing.add_assoc]

theorem mul_one (a : R) : a * 1 = a := by
  rw [CommRing.mul_comm, CommRing.one_mul]

theorem right_distrib (a b c : R) : (a + b) * c = a * c + b * c := by
  rw [CommRing.mul_comm, CommRing.left_distrib, CommRing.mul_comm c a, CommRing.mul_comm c b]

theorem mul_right_comm (a b c : R) : (a * b) * c = (a * c) * b := by
  rw [CommRing.mul_assoc, CommRing.mul_comm b c, ← CommRing.mul_assoc]

theorem zero_mul (a : R) : 0 * a = 0 := by
  have h : 0 * a + 0 * a = 0 * a + 0 := by
    rw [← right_distrib, CommRing.zero_add, add_zero]
  exact add_left_cancel h

theorem mul_zero (a : R) : a * 0 = 0 := by
  rw [CommRing.mul_comm, zero_mul]

theorem neg_eq_of_add_eq_zero {a b : R} (h : a + b = 0) : -a = b := by
  apply add_left_cancel (a := a)
  rw [add_right_neg, h]

theorem neg_neg (a : R) : -(-a) = a :=
  neg_eq_of_add_eq_zero (CommRing.add_left_neg a)

theorem neg_zero : -(0 : R) = 0 :=
  neg_eq_of_add_eq_zero (add_zero 0)

theorem neg_add (a b : R) : -(a + b) = -a + -b := by
  apply neg_eq_of_add_eq_zero
  calc
    (a + b) + (-a + -b) = (a + -a) + (b + -b) := by ac_rfl
    _ = 0 := by rw [add_right_neg, add_right_neg, add_zero]

theorem neg_mul (a b : R) : (-a) * b = -(a * b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← right_distrib, add_right_neg, zero_mul]

theorem mul_neg (a b : R) : a * (-b) = -(a * b) := by
  rw [CommRing.mul_comm, neg_mul, CommRing.mul_comm]

theorem neg_mul_neg (a b : R) : (-a) * (-b) = a * b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem sub_self (a : R) : a - a = 0 := by
  rw [CommRing.sub_eq_add_neg, add_right_neg]

theorem sub_zero (a : R) : a - 0 = a := by
  rw [CommRing.sub_eq_add_neg, neg_zero, add_zero]

theorem zero_sub (a : R) : 0 - a = -a := by
  rw [CommRing.sub_eq_add_neg, CommRing.zero_add]

theorem neg_sub (a b : R) : -(a - b) = b - a := by
  rw [CommRing.sub_eq_add_neg, neg_add, neg_neg, CommRing.add_comm, ← CommRing.sub_eq_add_neg]

theorem sub_mul (a b c : R) : (a - b) * c = a * c - b * c := by
  rw [CommRing.sub_eq_add_neg, right_distrib, neg_mul, ← CommRing.sub_eq_add_neg]

theorem mul_sub (a b c : R) : a * (b - c) = a * b - a * c := by
  rw [CommRing.sub_eq_add_neg, CommRing.left_distrib, mul_neg, ← CommRing.sub_eq_add_neg]

theorem sub_add_cancel (a b : R) : (a - b) + b = a := by
  rw [CommRing.sub_eq_add_neg, CommRing.add_assoc, CommRing.add_left_neg, add_zero]

theorem add_sub_cancel (a b : R) : (a + b) - b = a := by
  rw [CommRing.sub_eq_add_neg, CommRing.add_assoc, add_right_neg, add_zero]

theorem sub_add_eq_add_sub (a b c : R) : (a - b) + c = (a + c) - b := by
  rw [CommRing.sub_eq_add_neg, add_right_comm, ← CommRing.sub_eq_add_neg]

theorem add_sub_assoc (a b c : R) : a + (b - c) = (a + b) - c := by
  rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.add_assoc]

theorem sub_sub_eq_sub_add (a b c : R) : a - b - c = a - (b + c) := by
  rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.add_assoc,
    ← neg_add, ← CommRing.sub_eq_add_neg]

theorem pow_one (a : R) : a ^ 1 = a := by
  rw [CommRing.pow_succ a 0, CommRing.pow_zero, CommRing.one_mul]

theorem pow_two (a : R) : a ^ 2 = a * a := by
  rw [CommRing.pow_succ a 1, pow_one]

theorem pow_three (a : R) : a ^ 3 = a * a * a := by
  rw [CommRing.pow_succ a 2, pow_two]

theorem pow_four (a : R) : a ^ 4 = a * a * a * a := by
  rw [CommRing.pow_succ a 3, pow_three]

theorem pow_add (a : R) (m n : Nat) : a ^ (m + n) = a ^ m * a ^ n := by
  induction n with
  | zero => rw [Nat.add_zero, CommRing.pow_zero, mul_one]
  | succ n ih =>
    rw [Nat.add_succ, CommRing.pow_succ, ih, CommRing.pow_succ, CommRing.mul_assoc]

theorem mul_pow (a b : R) (n : Nat) : (a * b) ^ n = a ^ n * b ^ n := by
  induction n with
  | zero => rw [CommRing.pow_zero, CommRing.pow_zero, CommRing.pow_zero, mul_one]
  | succ n ih =>
    rw [CommRing.pow_succ, CommRing.pow_succ, CommRing.pow_succ, ih]
    ac_rfl

theorem one_pow (n : Nat) : (1 : R) ^ n = 1 := by
  induction n with
  | zero => rw [CommRing.pow_zero]
  | succ n ih => rw [CommRing.pow_succ, ih, CommRing.one_mul]

theorem neg_one_pow_succ (n : Nat) : (-1 : R) ^ (n + 1) = -((-1 : R) ^ n) := by
  rw [CommRing.pow_succ, mul_neg, mul_one]

theorem neg_one_sq : (-1 : R) ^ 2 = 1 := by
  rw [pow_two, neg_mul_neg, CommRing.one_mul]

theorem neg_one_cube : (-1 : R) ^ 3 = -1 := by
  rw [CommRing.pow_succ, neg_one_sq, CommRing.one_mul]

theorem neg_one_pow_four : (-1 : R) ^ 4 = 1 := by
  rw [CommRing.pow_succ, neg_one_cube, neg_mul_neg, CommRing.one_mul]

theorem neg_one_pow_five : (-1 : R) ^ 5 = -1 := by
  rw [CommRing.pow_succ, neg_one_pow_four, CommRing.one_mul]

theorem natCast_one : (Nat.cast 1 : R) = 1 := by
  rw [CommRing.natCast_succ, CommRing.natCast_zero, CommRing.zero_add]

theorem natCast_add (m n : Nat) : (Nat.cast (m + n) : R) = (Nat.cast m : R) + (Nat.cast n : R) := by
  induction n with
  | zero => rw [Nat.add_zero, CommRing.natCast_zero, add_zero]
  | succ n ih =>
    rw [Nat.add_succ, CommRing.natCast_succ, CommRing.natCast_succ, ih, CommRing.add_assoc]

theorem natCast_mul (m n : Nat) : (Nat.cast (m * n) : R) = (Nat.cast m : R) * (Nat.cast n : R) := by
  induction n with
  | zero => rw [Nat.mul_zero, CommRing.natCast_zero, mul_zero]
  | succ n ih =>
    rw [Nat.mul_succ, natCast_add, ih, CommRing.natCast_succ, CommRing.left_distrib, mul_one]

theorem natCast_two : (2 : R) = 1 + 1 := by
  change (Nat.cast 2 : R) = 1 + 1
  rw [CommRing.natCast_succ, natCast_one]

theorem natCast_three : (3 : R) = 1 + 1 + 1 := by
  change (Nat.cast 3 : R) = 1 + 1 + 1
  rw [CommRing.natCast_succ]
  have h2 : (Nat.cast 2 : R) = 1 + 1 := natCast_two
  rw [h2]

theorem two_mul (a : R) : (2 : R) * a = a + a := by
  rw [natCast_two, right_distrib, CommRing.one_mul]

theorem three_mul (a : R) : (3 : R) * a = a + a + a := by
  rw [natCast_three, right_distrib, right_distrib, CommRing.one_mul]

theorem add_sq_eq (u v : R) : (u + v) ^ 2 = (u ^ 2 + v ^ 2) + (2 : R) * (u * v) := by
  rw [pow_two, right_distrib, CommRing.left_distrib, CommRing.left_distrib,
    CommRing.mul_comm v u, pow_two u, pow_two v, two_mul (u * v)]
  ac_rfl

theorem sub_sq_eq (u v : R) : (u - v) ^ 2 = (u ^ 2 + v ^ 2) - (2 : R) * (u * v) := by
  rw [pow_two, sub_mul, mul_sub, mul_sub, CommRing.mul_comm v u]
  simp only [CommRing.sub_eq_add_neg, neg_add, neg_neg]
  have h : (u * u + -(u * v)) + (-(u * v) + v * v) = (u * u + v * v) + -((u * v) + (u * v)) := by
    rw [neg_add]
    ac_rfl
  rw [h, pow_two u, pow_two v, two_mul (u * v)]

end CommRingLemmas

section OrderedLemmas

variable {R : Type u} [LinearOrderedCommRing R]

theorem add_le_add_right {a b : R} (h : a ≤ b) (c : R) : a + c ≤ b + c := by
  rw [CommRing.add_comm a c, CommRing.add_comm b c]
  exact LinearOrderedCommRing.add_le_add_left h c

theorem add_le_add {a b c d : R} (hab : a ≤ b) (hcd : c ≤ d) : a + c ≤ b + d :=
  LinearOrderedCommRing.le_trans (add_le_add_right hab c) (LinearOrderedCommRing.add_le_add_left hcd b)

theorem sub_nonneg_of_le {a b : R} (h : a ≤ b) : 0 ≤ b - a := by
  have h1 := add_le_add_right h (-a)
  rwa [add_right_neg, ← CommRing.sub_eq_add_neg] at h1

theorem le_of_sub_nonneg {a b : R} (h : 0 ≤ b - a) : a ≤ b := by
  have h1 := add_le_add_right h a
  rw [CommRing.zero_add, sub_add_cancel] at h1
  exact h1

theorem neg_nonneg_of_nonpos {a : R} (h : a ≤ 0) : 0 ≤ -a := by
  have h1 := sub_nonneg_of_le h
  rwa [zero_sub] at h1

theorem sq_nonneg (a : R) : 0 ≤ a ^ 2 := by
  rw [pow_two]
  rcases LinearOrderedCommRing.le_total 0 a with ha | ha
  · exact LinearOrderedCommRing.mul_nonneg ha ha
  · have hna : 0 ≤ -a := neg_nonneg_of_nonpos ha
    rw [← neg_mul_neg a a]
    exact LinearOrderedCommRing.mul_nonneg hna hna

theorem mul_le_mul_of_nonneg_left {a b c : R} (h : a ≤ b) (hc : 0 ≤ c) : c * a ≤ c * b := by
  apply le_of_sub_nonneg
  rw [← mul_sub]
  exact LinearOrderedCommRing.mul_nonneg hc (sub_nonneg_of_le h)

theorem mul_le_mul_of_nonneg_right {a b c : R} (h : a ≤ b) (hc : 0 ≤ c) : a * c ≤ b * c := by
  rw [CommRing.mul_comm a c, CommRing.mul_comm b c]
  exact mul_le_mul_of_nonneg_left h hc

theorem natCast_nonneg (n : Nat) : (0 : R) ≤ (Nat.cast n : R) := by
  induction n with
  | zero =>
    rw [CommRing.natCast_zero]
    exact LinearOrderedCommRing.le_refl 0
  | succ n ih =>
    rw [CommRing.natCast_succ]
    have h01 : (0 : R) ≤ 1 := by
      have hsq : (0 : R) ≤ (1 : R) ^ 2 := sq_nonneg 1
      rwa [pow_two, CommRing.one_mul] at hsq
    have hsum := add_le_add ih h01
    rwa [CommRing.zero_add] at hsum

theorem le_add_of_nonneg_right {a b : R} (hb : 0 ≤ b) : a ≤ a + b := by
  have h := LinearOrderedCommRing.add_le_add_left hb a
  rwa [add_zero] at h

theorem le_add_of_nonneg_left {a b : R} (ha : 0 ≤ a) : b ≤ a + b := by
  rw [CommRing.add_comm]
  exact le_add_of_nonneg_right ha

theorem strict_lt_of_sq_lt {a b : R} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hlt : a ^ 2 ≤ b ^ 2 ∧ ¬ b ^ 2 ≤ a ^ 2) :
    a ≤ b ∧ ¬ b ≤ a := by
  rcases LinearOrderedCommRing.le_total a b with hab | hba
  · refine ⟨hab, ?_⟩
    intro hba
    have heq : a = b := LinearOrderedCommRing.le_antisymm hab hba
    subst heq
    exact hlt.2 (LinearOrderedCommRing.le_refl _)
  · have hsq : b ^ 2 ≤ a ^ 2 := by
      rw [pow_two, pow_two]
      exact LinearOrderedCommRing.le_trans
        (mul_le_mul_of_nonneg_left hba hb)
        (mul_le_mul_of_nonneg_right hba ha)
    exact False.elim (hlt.2 hsq)

end OrderedLemmas

end RingOps

open RingOps

instance : CommRing Int where
  add_assoc := Int.add_assoc
  add_comm := Int.add_comm
  zero_add := Int.zero_add
  add_left_neg := Int.add_left_neg
  sub_eq_add_neg := @Int.sub_eq_add_neg
  mul_assoc := Int.mul_assoc
  mul_comm := Int.mul_comm
  one_mul := Int.one_mul
  left_distrib := Int.mul_add
  natCast_zero := rfl
  natCast_succ _ := rfl
  pow_zero := Int.pow_zero
  pow_succ := Int.pow_succ

instance : LinearOrderedCommRing Int where
  le_refl := Int.le_refl
  le_trans := Int.le_trans
  le_antisymm := Int.le_antisymm
  le_total := Int.le_total
  add_le_add_left := @Int.add_le_add_left
  mul_nonneg := @Int.mul_nonneg

instance : CommRing Rat where
  add_assoc := Rat.add_assoc
  add_comm := Rat.add_comm
  zero_add := Rat.zero_add
  add_left_neg a := by rw [Rat.add_comm]; exact Rat.add_neg_cancel a
  sub_eq_add_neg := Rat.sub_eq_add_neg
  mul_assoc := Rat.mul_assoc
  mul_comm := Rat.mul_comm
  one_mul := Rat.one_mul
  left_distrib := Rat.mul_add
  natCast_zero := rfl
  natCast_succ _ := by simp [Nat.cast]
  pow_zero := Rat.pow_zero
  pow_succ := Rat.pow_succ

instance : LinearOrderedCommRing Rat where
  le_refl := @Rat.le_refl
  le_trans := @Rat.le_trans
  le_antisymm := @Rat.le_antisymm
  le_total := @Rat.le_total
  add_le_add_left h _ := (Rat.add_le_add_left).mpr h
  mul_nonneg := @Rat.mul_nonneg

/-! #### Binomial Coefficients & `sumRange` / `sumOneTo` Infrastructure -/

/-- Binomial coefficient `\binom{n}{k}`. -/
def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

theorem binom_zero_right (n : Nat) : binom n 0 = 1 := by cases n <;> rfl
theorem binom_zero_left_succ (k : Nat) : binom 0 (k + 1) = 0 := rfl
theorem binom_succ_succ (n k : Nat) : binom (n + 1) (k + 1) = binom n k + binom n (k + 1) := rfl

theorem binom_eq_zero_of_lt (n k : Nat) (h : n < k) : binom n k = 0 := by
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => omega
    | succ k => rfl
  | succ n ih =>
    cases k with
    | zero => omega
    | succ k =>
      rw [binom_succ_succ, ih k (by omega), ih (k + 1) (by omega)]

theorem binom_self (n : Nat) : binom n n = 1 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [binom_succ_succ, ih, binom_eq_zero_of_lt n (n + 1) (by omega)]

theorem binom_one (n : Nat) : binom n 1 = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [binom_succ_succ, binom_zero_right, ih, Nat.add_comm]

/-- Finite sum over `0, 1, ..., n - 1`. -/
def sumRange {R : Type u} [Add R] [Zero R] : Nat → (Nat → R) → R
  | 0, _ => 0
  | n + 1, f => sumRange n f + f n

/-- Finite sum over `1, 2, ..., K`. -/
def sumOneTo {R : Type u} [Add R] [Zero R] (K : Nat) (f : Nat → R) : R :=
  sumRange K (fun i => f (i + 1))

section SumRangeLemmas

variable {R : Type u} [CommRing R]

theorem sumRange_zero (f : Nat → R) : sumRange 0 f = 0 := rfl
theorem sumRange_succ (n : Nat) (f : Nat → R) : sumRange (n + 1) f = sumRange n f + f n := rfl

theorem sumRange_congr (n : Nat) {f g : Nat → R} (h : ∀ i, i < n → f i = g i) :
    sumRange n f = sumRange n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumRange_succ, sumRange_succ, ih (fun i hi => h i (by omega)), h n (by omega)]

theorem sumRange_zero_fn (n : Nat) : sumRange n (fun _ => (0 : R)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumRange_succ, ih, add_zero]

theorem sumRange_eq_zero_of_all_zero (n : Nat) (f : Nat → R) (h : ∀ i, i < n → f i = 0) :
    sumRange n f = 0 := by
  rw [sumRange_congr n h, sumRange_zero_fn]

theorem sumRange_add (n : Nat) (f g : Nat → R) :
    sumRange n (fun i => f i + g i) = sumRange n f + sumRange n g := by
  induction n with
  | zero => rw [sumRange_zero, sumRange_zero, sumRange_zero, add_zero]
  | succ n ih =>
    rw [sumRange_succ, sumRange_succ, sumRange_succ, ih]
    ac_rfl

theorem sumRange_neg (n : Nat) (f : Nat → R) :
    sumRange n (fun i => -(f i)) = -(sumRange n f) := by
  induction n with
  | zero => rw [sumRange_zero, sumRange_zero, neg_zero]
  | succ n ih => rw [sumRange_succ, sumRange_succ, ih, neg_add]

theorem sumRange_sub (n : Nat) (f g : Nat → R) :
    sumRange n (fun i => f i - g i) = sumRange n f - sumRange n g := by
  have h1 : sumRange n (fun i => f i - g i) = sumRange n (fun i => f i + -(g i)) :=
    sumRange_congr n (fun _ _ => CommRing.sub_eq_add_neg _ _)
  rw [h1, sumRange_add, sumRange_neg, ← CommRing.sub_eq_add_neg]

theorem sumRange_mul_left (n : Nat) (c : R) (f : Nat → R) :
    sumRange n (fun i => c * f i) = c * sumRange n f := by
  induction n with
  | zero => rw [sumRange_zero, sumRange_zero, mul_zero]
  | succ n ih => rw [sumRange_succ, sumRange_succ, ih, CommRing.left_distrib]

theorem sumRange_mul_right (n : Nat) (f : Nat → R) (c : R) :
    sumRange n (fun i => f i * c) = sumRange n f * c := by
  induction n with
  | zero => rw [sumRange_zero, sumRange_zero, zero_mul]
  | succ n ih => rw [sumRange_succ, sumRange_succ, ih, right_distrib]

theorem sumRange_comm (m n : Nat) (F : Nat → Nat → R) :
    sumRange m (fun i => sumRange n (fun j => F i j)) =
      sumRange n (fun j => sumRange m (fun i => F i j)) := by
  induction m with
  | zero =>
    rw [sumRange_zero]
    symm
    exact sumRange_zero_fn n
  | succ m ih =>
    rw [sumRange_succ, ih]
    symm
    exact sumRange_add n (fun j => sumRange m (fun i => F i j)) (fun j => F m j)

theorem sumRange_succ_left (n : Nat) (f : Nat → R) :
    sumRange (n + 1) f = f 0 + sumRange n (fun i => f (i + 1)) := by
  induction n with
  | zero => rw [sumRange_succ, sumRange_zero, sumRange_zero, CommRing.zero_add, add_zero]
  | succ n ih =>
    rw [sumRange_succ, ih, sumRange_succ, CommRing.add_assoc]

theorem sumRange_ite_eq (m t : Nat) (f : Nat → R) :
    sumRange m (fun j => if j = t then f j else 0) = if t < m then f t else 0 := by
  induction m with
  | zero => simp [sumRange_zero]
  | succ m ih =>
    rw [sumRange_succ, ih]
    by_cases htm : t < m
    · have hne : m ≠ t := by omega
      have hlt : t < m + 1 := by omega
      simp [htm, hne, hlt, add_zero]
    · by_cases heq : m = t
      · subst heq
        simp [htm, CommRing.zero_add]
      · have hnlt : ¬ t < m + 1 := by omega
        simp [htm, heq, hnlt, add_zero]

theorem sumRange_mono_zero {m M : Nat} (hm : m ≤ M) (f : Nat → R)
    (hz : ∀ i, m ≤ i → i < M → f i = 0) :
    sumRange m f = sumRange M f := by
  induction M with
  | zero =>
    have hm0 : m = 0 := by omega
    subst hm0
    rfl
  | succ M ih =>
    by_cases hle : m ≤ M
    · have hih := ih hle (fun i hi1 hi2 => hz i hi1 (by omega))
      rw [sumRange_succ, hih, hz M hle (by omega), add_zero]
    · have heq : m = M + 1 := by omega
      subst heq
      rfl

theorem sumOneTo_zero (f : Nat → R) : sumOneTo 0 f = 0 := rfl
theorem sumOneTo_succ (K : Nat) (f : Nat → R) :
    sumOneTo (K + 1) f = sumOneTo K f + f (K + 1) := rfl

theorem sumOneTo_congr (K : Nat) {f g : Nat → R} (h : ∀ j, 1 ≤ j → j ≤ K → f j = g j) :
    sumOneTo K f = sumOneTo K g :=
  sumRange_congr K (fun i hi => h (i + 1) (by omega) (by omega))

theorem sumOneTo_mul_left (K : Nat) (c : R) (f : Nat → R) :
    sumOneTo K (fun j => c * f j) = c * sumOneTo K f :=
  sumRange_mul_left K c (fun i => f (i + 1))

/-- Binomial expansion `(1 + X)^K = ∑_{j=0}^K binom(K, j) * X^j` over any `CommRing R`. -/
theorem binom_pow_one_add (X : R) (K : Nat) :
    (1 + X) ^ K = sumRange (K + 1) (fun j => (binom K j : R) * X ^ j) := by
  induction K with
  | zero =>
    rw [CommRing.pow_zero, sumRange_succ, sumRange_zero, CommRing.zero_add,
      binom_zero_right, CommRing.pow_zero, natCast_one, mul_one]
  | succ K ih =>
    rw [CommRing.pow_succ, ih, CommRing.left_distrib, mul_one]
    have hmulX :
        sumRange (K + 1) (fun j => (binom K j : R) * X ^ j) * X =
          sumRange (K + 1) (fun j => (binom K j : R) * X ^ (j + 1)) := by
      rw [← sumRange_mul_right]
      apply sumRange_congr
      intro j _
      rw [CommRing.mul_assoc, ← CommRing.pow_succ]
    rw [hmulX]
    have hleft :
        sumRange (K + 1) (fun j => (binom K j : R) * X ^ j) =
          (binom K 0 : R) * X ^ 0 + sumRange K (fun i => (binom K (i + 1) : R) * X ^ (i + 1)) :=
      sumRange_succ_left K (fun j => (binom K j : R) * X ^ j)
    rw [hleft, sumRange_succ K (fun j => (binom K j : R) * X ^ (j + 1))]
    have h0 : (binom K 0 : R) * X ^ 0 = 1 := by
      rw [binom_zero_right, natCast_one, CommRing.pow_zero, mul_one]
    have htop : (binom K K : R) * X ^ (K + 1) = (binom (K + 1) (K + 1) : R) * X ^ (K + 1) := by
      rw [binom_self K, binom_self (K + 1)]
    rw [h0, htop]
    have hmid :
        sumRange K (fun i => (binom K (i + 1) : R) * X ^ (i + 1)) +
            sumRange K (fun j => (binom K j : R) * X ^ (j + 1)) =
          sumRange K (fun j => (binom (K + 1) (j + 1) : R) * X ^ (j + 1)) := by
      rw [← sumRange_add]
      apply sumRange_congr
      intro j _
      rw [binom_succ_succ, natCast_add, right_distrib, CommRing.add_comm]
    have hre :
        (1 + sumRange K (fun i => (binom K (i + 1) : R) * X ^ (i + 1))) +
            (sumRange K (fun j => (binom K j : R) * X ^ (j + 1)) +
              (binom (K + 1) (K + 1) : R) * X ^ (K + 1)) =
          (1 + (sumRange K (fun i => (binom K (i + 1) : R) * X ^ (i + 1)) +
              sumRange K (fun j => (binom K j : R) * X ^ (j + 1)))) +
            (binom (K + 1) (K + 1) : R) * X ^ (K + 1) := by ac_rfl
    rw [hre, hmid]
    symm
    rw [sumRange_succ (K + 1), sumRange_succ_left K]
    have h0' : (binom (K + 1) 0 : R) * X ^ 0 = 1 := by
      rw [binom_zero_right, natCast_one, CommRing.pow_zero, mul_one]
    rw [h0']

/-- Alternating binomial expansion `(1 - Y)^K = ∑_{j=0}^K (-1)^j * binom(K, j) * Y^j`. -/
theorem binom_pow_one_sub (Y : R) (K : Nat) :
    (1 - Y) ^ K = sumRange (K + 1) (fun j => (-1 : R) ^ j * (binom K j : R) * Y ^ j) := by
  rw [CommRing.sub_eq_add_neg, binom_pow_one_add (-Y) K]
  apply sumRange_congr
  intro j _
  have hny : (-Y) ^ j = (-1 : R) ^ j * Y ^ j := by
    have h1 : -Y = (-1 : R) * Y := by rw [neg_mul, CommRing.one_mul]
    rw [h1, mul_pow]
  rw [hny]
  ac_rfl

/-- Partition of unity `1 = ∑_{j=1}^K (-1)^{j-1} \binom{K}{j} Y^j + (1 - Y)^K`. -/
theorem partition_of_unity_one_sub_pow (Y : R) (K : Nat) :
    (1 : R) =
      sumOneTo K (fun j => (-1 : R) ^ (j - 1) * (binom K j : R) * Y ^ j) + (1 - Y) ^ K := by
  rw [binom_pow_one_sub Y K, sumRange_succ_left]
  have h0 : (-1 : R) ^ 0 * (binom K 0 : R) * Y ^ 0 = 1 := by
    rw [CommRing.pow_zero, binom_zero_right, natCast_one, CommRing.pow_zero, mul_one, mul_one]
  rw [h0]
  have hneg :
      sumRange K (fun i => (-1 : R) ^ (i + 1) * (binom K (i + 1) : R) * Y ^ (i + 1)) =
        -(sumOneTo K (fun j => (-1 : R) ^ (j - 1) * (binom K j : R) * Y ^ j)) := by
    unfold sumOneTo
    rw [← sumRange_neg]
    apply sumRange_congr
    intro i _
    dsimp only
    have hs : (i + 1 - 1 : Nat) = i := Nat.add_sub_cancel i 1
    rw [hs, neg_one_pow_succ, neg_mul, neg_mul]
  rw [hneg, add_left_comm, add_right_neg, add_zero]

end SumRangeLemmas

/-! #### Finite Lists, `sumList`, `sumFin`, & Bijective Reindexing -/

/-- Explicit finite enumeration of a finite index type `α` with duplicate-free elements. -/
class FinIndex (α : Type u) where
  elems : List α
  nodup_elems : elems.Nodup
  mem_elems : ∀ x : α, x ∈ elems

/-- Cardinality of a finite index type. -/
def FinIndex.card (α : Type u) [inst : FinIndex α] : Nat :=
  inst.elems.length

instance (n : Nat) : FinIndex (Fin n) where
  elems := List.finRange n
  nodup_elems := List.nodup_finRange n
  mem_elems := List.mem_finRange

theorem finIndex_card_fin (n : Nat) : FinIndex.card (Fin n) = n :=
  List.length_finRange (n := n)

/-- Finite sum over an arbitrary list of indices. -/
def sumList {α : Type u} {R : Type v} [Add R] [Zero R] (xs : List α) (f : α → R) : R :=
  match xs with
  | [] => 0
  | a :: as => f a + sumList as f

/-- Finite sum over a finite index type `α`. -/
def sumFin {α : Type u} [FinIndex α] {R : Type v} [Add R] [Zero R] (f : α → R) : R :=
  sumList FinIndex.elems f

section SumListLemmas

theorem sumList_nil {α : Type u} {R : Type v} [Add R] [Zero R] (f : α → R) :
    sumList [] f = 0 := rfl

theorem sumList_cons {α : Type u} {R : Type v} [Add R] [Zero R] (a : α) (as : List α) (f : α → R) :
    sumList (a :: as) f = f a + sumList as f := rfl

theorem sumList_congr {α : Type u} {R : Type v} [Add R] [Zero R]
    {xs : List α} {f g : α → R} (h : ∀ x ∈ xs, f x = g x) :
    sumList xs f = sumList xs g := by
  induction xs with
  | nil => rfl
  | cons a as ih =>
    have ha : f a = g a := h a (List.Mem.head as)
    have has : ∀ x ∈ as, f x = g x := fun x hx => h x (List.Mem.tail a hx)
    simp only [sumList_cons, ha, ih has]

theorem sumList_zero {α : Type u} {R : Type v} [CommRing R] (xs : List α) :
    sumList xs (fun _ => (0 : R)) = 0 := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => simp only [sumList_cons, ih, CommRing.zero_add]

theorem sumList_add {α : Type u} {R : Type v} [CommRing R]
    (xs : List α) (f g : α → R) :
    sumList xs (fun x => f x + g x) = sumList xs f + sumList xs g := by
  induction xs with
  | nil => simp only [sumList_nil, CommRing.zero_add]
  | cons a as ih =>
    simp only [sumList_cons, ih]
    ac_rfl

theorem sumList_neg {α : Type u} {R : Type v} [CommRing R]
    (xs : List α) (f : α → R) :
    sumList xs (fun x => -(f x)) = -(sumList xs f) := by
  induction xs with
  | nil => simp only [sumList_nil, neg_zero]
  | cons a as ih => simp only [sumList_cons, ih, neg_add]

theorem sumList_sub {α : Type u} {R : Type v} [CommRing R]
    (xs : List α) (f g : α → R) :
    sumList xs (fun x => f x - g x) = sumList xs f - sumList xs g := by
  have h1 : sumList xs (fun x => f x - g x) = sumList xs (fun x => f x + -(g x)) :=
    sumList_congr (fun _ _ => CommRing.sub_eq_add_neg _ _)
  rw [h1, sumList_add, sumList_neg, ← CommRing.sub_eq_add_neg]

theorem sumList_const {α : Type u} {R : Type v} [CommRing R]
    (xs : List α) (c : R) :
    sumList xs (fun _ => c) = (xs.length : R) * c := by
  induction xs with
  | nil =>
    change 0 = (Nat.cast 0 : R) * c
    rw [CommRing.natCast_zero, zero_mul]
  | cons _ as ih =>
    change c + sumList as (fun _ => c) = (Nat.cast (as.length + 1) : R) * c
    rw [ih, CommRing.natCast_succ, right_distrib, CommRing.one_mul, CommRing.add_comm]

theorem sumList_mul_left {α : Type u} {R : Type v} [CommRing R]
    (xs : List α) (c : R) (f : α → R) :
    sumList xs (fun x => c * f x) = c * sumList xs f := by
  induction xs with
  | nil => simp only [sumList_nil, mul_zero]
  | cons a as ih => simp only [sumList_cons, ih, CommRing.left_distrib]

theorem sumList_mul_right {α : Type u} {R : Type v} [CommRing R]
    (xs : List α) (f : α → R) (c : R) :
    sumList xs (fun x => f x * c) = sumList xs f * c := by
  induction xs with
  | nil => simp only [sumList_nil, zero_mul]
  | cons a as ih => simp only [sumList_cons, ih, right_distrib]

theorem sumList_comm {α : Type u} {β : Type v} {R : Type w} [CommRing R]
    (xs : List α) (ys : List β) (f : α → β → R) :
    sumList xs (fun x => sumList ys (fun y => f x y)) =
      sumList ys (fun y => sumList xs (fun x => f x y)) := by
  induction xs with
  | nil =>
    simp only [sumList_nil]
    symm
    exact sumList_zero ys
  | cons a as ih =>
    simp only [sumList_cons, ih]
    symm
    exact sumList_add ys (fun y => f a y) (fun y => sumList as (fun x => f x y))

theorem sumList_mul_sumList {α : Type u} {β : Type v} {R : Type w} [CommRing R]
    (xs : List α) (ys : List β) (f : α → R) (g : β → R) :
    sumList xs f * sumList ys g =
      sumList xs (fun x => sumList ys (fun y => f x * g y)) := by
  rw [← sumList_mul_right xs f (sumList ys g)]
  apply sumList_congr
  intro x _
  rw [sumList_mul_left]

theorem sumList_nonneg {α : Type u} {R : Type v} [LinearOrderedCommRing R]
    (xs : List α) (f : α → R) (hf : ∀ x ∈ xs, 0 ≤ f x) :
    0 ≤ sumList xs f := by
  induction xs with
  | nil => exact LinearOrderedCommRing.le_refl 0
  | cons a as ih =>
    have ha : 0 ≤ f a := hf a (List.Mem.head as)
    have has : 0 ≤ sumList as f := ih (fun x hx => hf x (List.Mem.tail a hx))
    have hsum : 0 + 0 ≤ f a + sumList as f := add_le_add ha has
    rwa [CommRing.zero_add] at hsum

theorem sumList_le_sumList {α : Type u} {R : Type v} [LinearOrderedCommRing R]
    (xs : List α) (f g : α → R) (hf : ∀ x ∈ xs, f x ≤ g x) :
    sumList xs f ≤ sumList xs g := by
  induction xs with
  | nil => exact LinearOrderedCommRing.le_refl 0
  | cons a as ih =>
    have ha : f a ≤ g a := hf a (List.Mem.head as)
    have has : sumList as f ≤ sumList as g := ih (fun x hx => hf x (List.Mem.tail a hx))
    exact add_le_add ha has

theorem mem_le_sumList {α : Type u} {R : Type v} [LinearOrderedCommRing R]
    {xs : List α} {f : α → R} {a : α} (ha : a ∈ xs) (hf : ∀ x ∈ xs, 0 ≤ f x) :
    f a ≤ sumList xs f := by
  induction xs with
  | nil => cases ha
  | cons b bs ih =>
    have hb : 0 ≤ f b := hf b (List.Mem.head bs)
    have hbs : ∀ x ∈ bs, 0 ≤ f x := fun x hx => hf x (List.Mem.tail b hx)
    cases ha with
    | head _ =>
      have h0 : 0 ≤ sumList bs f := sumList_nonneg bs f hbs
      have hle := LinearOrderedCommRing.add_le_add_left h0 (f a)
      rwa [add_zero] at hle
    | tail _ hmem =>
      have h1 : f a ≤ sumList bs f := ih hmem hbs
      have h2 := add_le_add hb h1
      rwa [CommRing.zero_add] at h2

theorem sumList_split_elem {α : Type u} {R : Type v} [DecidableEq α] [CommRing R]
    (xs : List α) (hnd : xs.Nodup) {v0 : α} (hv0 : v0 ∈ xs) (f : α → R) :
    sumList xs f = f v0 + sumList xs (fun v => if v = v0 then 0 else f v) := by
  induction xs with
  | nil => cases hv0
  | cons a as ih =>
    have hcons := List.nodup_cons.mp hnd
    have ha_nmem : a ∉ as := hcons.1
    have has_nd : as.Nodup := hcons.2
    cases hv0 with
    | head _ =>
      have hrest : sumList as (fun v => if v = v0 then 0 else f v) = sumList as f := by
        apply sumList_congr
        intro v hv
        have hne : v ≠ v0 := fun h => ha_nmem (h ▸ hv)
        simp [hne]
      change f v0 + sumList as f =
        f v0 + ((if v0 = v0 then (0 : R) else f v0) + sumList as (fun v => if v = v0 then 0 else f v))
      simp [hrest, CommRing.zero_add]
    | tail _ hmem =>
      have hne : a ≠ v0 := fun h => ha_nmem (h ▸ hmem)
      have hih := ih has_nd hmem
      change f a + sumList as f =
        f v0 + ((if a = v0 then (0 : R) else f a) + sumList as (fun v => if v = v0 then 0 else f v))
      simp [hne]
      rw [hih, add_left_comm]

theorem sumList_erase_split {α : Type u} {R : Type v} [DecidableEq α] [CommRing R]
    (ys : List α) (hnd : ys.Nodup) {b0 : α} (hb0 : b0 ∈ ys) (f : α → R) :
    sumList ys f = f b0 + sumList (ys.erase b0) f := by
  induction ys with
  | nil => cases hb0
  | cons y ys ih =>
    have hcons := List.nodup_cons.mp hnd
    cases hb0 with
    | head _ =>
      simp [List.erase_cons_head, sumList_cons]
    | tail _ hmem =>
      have hne : y ≠ b0 := fun h => hcons.1 (h ▸ hmem)
      have hne_beq : (y == b0) = false := beq_false_of_ne hne
      have her : (y :: ys).erase b0 = y :: ys.erase b0 :=
        List.erase_cons_tail (by rw [hne_beq]; decide)
      rw [her, sumList_cons, sumList_cons, ih hcons.2 hmem, add_left_comm]

theorem sumList_bij {α : Type u} {β : Type v} {R : Type w}
    [DecidableEq α] [DecidableEq β] [CommRing R]
    (xs : List α) (hxs : xs.Nodup)
    (ys : List β) (hys : ys.Nodup)
    (σ : α → β) (f : β → R)
    (hmem : ∀ a ∈ xs, σ a ∈ ys)
    (hsurj : ∀ b ∈ ys, ∃ a ∈ xs, σ a = b)
    (hinj : ∀ a1 ∈ xs, ∀ a2 ∈ xs, σ a1 = σ a2 → a1 = a2) :
    sumList xs (fun a => f (σ a)) = sumList ys f := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons b bs =>
      rcases hsurj b (List.Mem.head bs) with ⟨a, ha, _⟩
      cases ha
  | cons a as ih =>
    have hcons := List.nodup_cons.mp hxs
    have ha_mem : σ a ∈ ys := hmem a (List.Mem.head as)
    rw [sumList_cons, sumList_erase_split ys hys ha_mem f]
    congr 1
    apply ih hcons.2 (ys.erase (σ a)) (hys.erase (σ a))
    · intro x hx
      have hxy : σ x ∈ ys := hmem x (List.Mem.tail a hx)
      have hne : σ x ≠ σ a := fun h =>
        hcons.1 ((hinj x (List.Mem.tail a hx) a (List.Mem.head as) h) ▸ hx)
      exact (List.mem_erase_of_ne hne).mpr hxy
    · intro b hb
      have hby : b ∈ ys := List.mem_of_mem_erase hb
      have hne : b ≠ σ a := by
        intro heq
        subst heq
        exact hys.not_mem_erase hb
      rcases hsurj b hby with ⟨x, hx, hσx⟩
      cases hx with
      | head _ => exact False.elim (hne hσx.symm)
      | tail _ hxa => exact ⟨x, hxa, hσx⟩
    · intro x1 hx1 x2 hx2
      exact hinj x1 (List.Mem.tail a hx1) x2 (List.Mem.tail a hx2)

/-- Ordered upper-triangular sum `∑_{a < b} (f a - f b)^2` for Cauchy–Schwarz. -/
def sumUpperSqDiff {κ : Type u} {R : Type v} [CommRing R] (f : κ → R) : List κ → R
  | [] => 0
  | a :: as => sumList as (fun x => (f a - f x) ^ 2) + sumUpperSqDiff f as

theorem sumUpperSqDiff_nonneg {κ : Type u} {R : Type v} [LinearOrderedCommRing R]
    (cols : List κ) (f : κ → R) : 0 ≤ sumUpperSqDiff f cols := by
  induction cols with
  | nil => exact LinearOrderedCommRing.le_refl 0
  | cons a as ih =>
    have h1 : 0 ≤ sumList as (fun x => (f a - f x) ^ 2) :=
      sumList_nonneg as _ (fun _ _ => sq_nonneg _)
    have hsum : 0 + 0 ≤ sumList as (fun x => (f a - f x) ^ 2) + sumUpperSqDiff f as :=
      add_le_add h1 ih
    rwa [CommRing.zero_add] at hsum

private theorem sumList_sq_diff {κ : Type u} {R : Type v} [CommRing R]
    (a : R) (cols : List κ) (f : κ → R) :
    sumList cols (fun x => (a - f x) ^ 2) =
      ((cols.length : R) * a ^ 2 + sumList cols (fun x => (f x) ^ 2)) -
        (2 : R) * (a * sumList cols f) := by
  have h1 :
      sumList cols (fun x => (a - f x) ^ 2) =
        sumList cols (fun x => (a ^ 2 + (f x) ^ 2) - (2 : R) * (a * f x)) :=
    sumList_congr (fun _ _ => sub_sq_eq a _)
  rw [h1, sumList_sub, sumList_add, sumList_const, sumList_mul_left, sumList_mul_left]

theorem cauchy_schwarz_gap_eq {κ : Type u} {R : Type v} [CommRing R]
    (cols : List κ) (f : κ → R) :
    (cols.length : R) * sumList cols (fun j => (f j) ^ 2) - (sumList cols f) ^ 2 =
      sumUpperSqDiff f cols := by
  induction cols with
  | nil =>
    change (Nat.cast 0 : R) * 0 - 0 ^ 2 = 0
    rw [CommRing.natCast_zero, zero_mul, pow_two, mul_zero, sub_self]
  | cons a as ih =>
    let n : R := (as.length : R)
    let S : R := sumList as f
    let Q : R := sumList as (fun j => (f j) ^ 2)
    have hstep :
        ((as.length + 1 : Nat) : R) * ((f a) ^ 2 + Q) - (f a + S) ^ 2 =
          ((n * (f a) ^ 2 + Q) - (2 : R) * (f a * S)) + (n * Q - S ^ 2) := by
      rw [CommRing.natCast_succ]
      change (n + 1) * ((f a) ^ 2 + Q) - (f a + S) ^ 2 =
        ((n * (f a) ^ 2 + Q) - (2 : R) * (f a * S)) + (n * Q - S ^ 2)
      rw [right_distrib, CommRing.one_mul, CommRing.left_distrib, add_sq_eq]
      simp only [CommRing.sub_eq_add_neg]
      rw [neg_add, neg_add]
      have hre : (n * (f a) ^ 2 + n * Q) + ((f a) ^ 2 + Q) +
            (-((f a) ^ 2) + -(S ^ 2) + -((2 : R) * (f a * S))) =
          (n * (f a) ^ 2 + Q + -((2 : R) * (f a * S))) + (n * Q + -(S ^ 2)) +
            ((f a) ^ 2 + -((f a) ^ 2)) := by ac_rfl
      rw [hre, add_right_neg, add_zero]
    change ((as.length + 1 : Nat) : R) * ((f a) ^ 2 + Q) - (f a + S) ^ 2 =
      sumList as (fun x => (f a - f x) ^ 2) + sumUpperSqDiff f as
    rw [hstep, sumList_sq_diff, ih]

theorem cauchy_schwarz_sumList_one {κ : Type u} {R : Type v} [LinearOrderedCommRing R]
    (cols : List κ) (f : κ → R) :
    (sumList cols f) ^ 2 ≤ (cols.length : R) * sumList cols (fun j => (f j) ^ 2) := by
  apply le_of_sub_nonneg
  rw [cauchy_schwarz_gap_eq]
  exact sumUpperSqDiff_nonneg cols f

end SumListLemmas

section SumListNatLemmas

theorem sumListNat_congr {α : Type u} {xs : List α} {f g : α → Nat}
    (h : ∀ x ∈ xs, f x = g x) :
    sumList xs f = sumList xs g := by
  induction xs with
  | nil => rfl
  | cons a as ih =>
    have ha : f a = g a := h a (List.Mem.head as)
    have has : ∀ x ∈ as, f x = g x := fun x hx => h x (List.Mem.tail a hx)
    simp only [sumList_cons, ha, ih has]

theorem sumListNat_add {α : Type u} (xs : List α) (f g : α → Nat) :
    sumList xs (fun x => f x + g x) = sumList xs f + sumList xs g := by
  induction xs with
  | nil => rfl
  | cons a as ih =>
    simp only [sumList_cons, ih]
    omega

theorem sumListNat_const {α : Type u} (xs : List α) (c : Nat) :
    sumList xs (fun _ => c) = xs.length * c := by
  induction xs with
  | nil => simp [sumList]
  | cons _ as ih =>
    simp only [sumList_cons, ih, List.length_cons, Nat.add_mul, Nat.one_mul]
    omega

theorem sumListNat_split_elem {α : Type u} [DecidableEq α]
    (xs : List α) (hnd : xs.Nodup) {v0 : α} (hv0 : v0 ∈ xs) (f : α → Nat) :
    sumList xs f = f v0 + sumList xs (fun v => if v = v0 then 0 else f v) := by
  induction xs with
  | nil => cases hv0
  | cons a as ih =>
    have hcons := List.nodup_cons.mp hnd
    cases hv0 with
    | head _ =>
      have hrest : sumList as (fun v => if v = v0 then 0 else f v) = sumList as f := by
        apply sumListNat_congr
        intro v hv
        have hne : v ≠ v0 := fun h => hcons.1 (h ▸ hv)
        simp [hne]
      simp only [sumList_cons, ite_true, hrest]
      omega
    | tail _ hmem =>
      have hne : a ≠ v0 := fun h => hcons.1 (h ▸ hmem)
      have hih := ih hcons.2 hmem
      simp only [sumList_cons, hne, ite_false]
      omega

theorem sumFinNat_ite_eq {α : Type u} [FinIndex α] [DecidableEq α]
    (v0 : α) (f : α → Nat) :
    sumFin (fun v : α => if v = v0 then f v else 0) = f v0 := by
  unfold sumFin
  have hsp := sumListNat_split_elem FinIndex.elems FinIndex.nodup_elems
    (FinIndex.mem_elems v0) (fun v => if v = v0 then f v else 0)
  simp only [ite_true] at hsp
  have h0 : sumList (FinIndex.elems : List α) (fun v => if v = v0 then 0 else if v = v0 then f v else 0) = 0 := by
    have hcon : sumList (FinIndex.elems : List α) (fun v => if v = v0 then 0 else if v = v0 then f v else 0) =
        sumList (FinIndex.elems : List α) (fun _ => 0) := by
      apply sumListNat_congr
      intro v _
      by_cases hv : v = v0 <;> simp [hv]
    rw [hcon, sumListNat_const, Nat.mul_zero]
  omega

end SumListNatLemmas

section SumFinLemmas

theorem sumFin_congr {α : Type u} [FinIndex α] {R : Type v} [Add R] [Zero R]
    {f g : α → R} (h : ∀ x : α, f x = g x) :
    sumFin f = sumFin g :=
  sumList_congr (fun x _ => h x)

theorem sumFin_zero {α : Type u} [FinIndex α] {R : Type v} [CommRing R] :
    sumFin (fun _ : α => (0 : R)) = 0 :=
  sumList_zero FinIndex.elems

theorem sumFin_add {α : Type u} [FinIndex α] {R : Type v} [CommRing R] (f g : α → R) :
    sumFin (fun x : α => f x + g x) = sumFin f + sumFin g :=
  sumList_add FinIndex.elems f g

theorem sumFin_neg {α : Type u} [FinIndex α] {R : Type v} [CommRing R] (f : α → R) :
    sumFin (fun x : α => -(f x)) = -(sumFin f) :=
  sumList_neg FinIndex.elems f

theorem sumFin_sub {α : Type u} [FinIndex α] {R : Type v} [CommRing R] (f g : α → R) :
    sumFin (fun x : α => f x - g x) = sumFin f - sumFin g :=
  sumList_sub FinIndex.elems f g

theorem sumFin_const {α : Type u} [FinIndex α] {R : Type v} [CommRing R] (c : R) :
    sumFin (fun _ : α => c) = (FinIndex.card α : R) * c :=
  sumList_const FinIndex.elems c

theorem sumFin_mul_left {α : Type u} [FinIndex α] {R : Type v} [CommRing R] (c : R) (f : α → R) :
    sumFin (fun x : α => c * f x) = c * sumFin f :=
  sumList_mul_left FinIndex.elems c f

theorem sumFin_mul_right {α : Type u} [FinIndex α] {R : Type v} [CommRing R] (f : α → R) (c : R) :
    sumFin (fun x : α => f x * c) = sumFin f * c :=
  sumList_mul_right FinIndex.elems f c

theorem sumFin_comm {α : Type u} {β : Type v} [FinIndex α] [FinIndex β] {R : Type w} [CommRing R]
    (f : α → β → R) :
    sumFin (fun x : α => sumFin (fun y : β => f x y)) =
      sumFin (fun y : β => sumFin (fun x : α => f x y)) :=
  sumList_comm FinIndex.elems FinIndex.elems f

theorem sumFin_mul_sumFin {α : Type u} {β : Type v} [FinIndex α] [FinIndex β] {R : Type w} [CommRing R]
    (f : α → R) (g : β → R) :
    sumFin f * sumFin g = sumFin (fun x : α => sumFin (fun y : β => f x * g y)) :=
  sumList_mul_sumList FinIndex.elems FinIndex.elems f g

theorem sumFin_nonneg {α : Type u} [FinIndex α] {R : Type v} [LinearOrderedCommRing R]
    (f : α → R) (hf : ∀ x : α, 0 ≤ f x) :
    0 ≤ sumFin f :=
  sumList_nonneg FinIndex.elems f (fun x _ => hf x)

theorem sumFin_le_sumFin {α : Type u} [FinIndex α] {R : Type v} [LinearOrderedCommRing R]
    (f g : α → R) (hf : ∀ x : α, f x ≤ g x) :
    sumFin f ≤ sumFin g :=
  sumList_le_sumList FinIndex.elems f g (fun x _ => hf x)

theorem mem_le_sumFin {α : Type u} [FinIndex α] {R : Type v} [LinearOrderedCommRing R]
    (f : α → R) (a : α) (hf : ∀ x : α, 0 ≤ f x) :
    f a ≤ sumFin f :=
  mem_le_sumList (FinIndex.mem_elems a) (fun x _ => hf x)

theorem sumFin_split_elem {α : Type u} [FinIndex α] [DecidableEq α] {R : Type v} [CommRing R]
    (v0 : α) (f : α → R) :
    sumFin f = f v0 + sumFin (fun v : α => if v = v0 then 0 else f v) :=
  sumList_split_elem FinIndex.elems FinIndex.nodup_elems (FinIndex.mem_elems v0) f

theorem sumFin_ite_eq {α : Type u} [FinIndex α] [DecidableEq α] {R : Type v} [CommRing R]
    (v0 : α) (f : α → R) :
    sumFin (fun v : α => if v = v0 then f v else 0) = f v0 := by
  have hsp := sumFin_split_elem v0 (fun v : α => if v = v0 then f v else 0)
  simp only [ite_true] at hsp
  have hrest : sumFin (fun v : α => if v = v0 then (0 : R) else if v = v0 then f v else 0) = 0 := by
    have hcon : sumFin (fun v : α => if v = v0 then (0 : R) else if v = v0 then f v else 0) =
        sumFin (fun _ : α => (0 : R)) := by
      apply sumFin_congr
      intro v
      by_cases hv : v = v0 <;> simp [hv]
    rw [hcon, sumFin_zero]
  rw [hrest, add_zero] at hsp
  exact hsp

theorem sumFin_bij {α : Type u} {β : Type v} [FinIndex α] [FinIndex β]
    [DecidableEq α] [DecidableEq β] {R : Type w} [CommRing R]
    (σ : α → β) (f : β → R)
    (hsurj : ∀ b : β, ∃ a : α, σ a = b)
    (hinj : ∀ a1 a2 : α, σ a1 = σ a2 → a1 = a2) :
    sumFin (fun a : α => f (σ a)) = sumFin f :=
  sumList_bij FinIndex.elems FinIndex.nodup_elems FinIndex.elems FinIndex.nodup_elems σ f
    (fun a _ => FinIndex.mem_elems (σ a))
    (fun b _ => let ⟨a, ha⟩ := hsurj b; ⟨a, FinIndex.mem_elems a, ha⟩)
    (fun a1 _ a2 _ h => hinj a1 a2 h)

theorem sumFin_filter_le {α : Type u} [FinIndex α] {R : Type v} [LinearOrderedCommRing R]
    (P : α → Prop) [DecidablePred P] (f : α → R) (hf : ∀ x : α, 0 ≤ f x) :
    sumFin (fun x : α => if P x then f x else 0) ≤ sumFin f := by
  apply sumFin_le_sumFin
  intro x
  by_cases hx : P x
  · simp [hx, LinearOrderedCommRing.le_refl]
  · simp [hx, hf x]

theorem cauchy_schwarz_sumFin_one {κ : Type u} [FinIndex κ] {R : Type v} [LinearOrderedCommRing R]
    (f : κ → R) :
    (sumFin f) ^ 2 ≤ (FinIndex.card κ : R) * sumFin (fun j => (f j) ^ 2) :=
  cauchy_schwarz_sumList_one FinIndex.elems f

end SumFinLemmas

/-! #### Finite Abelian Groups (`FinGroup`), Product Groups, & Modular Groups `Fin (m + 1)` -/

/-- Minimal finite abelian group with duplicate-free enumeration. -/
class FinGroup (G : Type u) extends FinIndex G, Zero G, Add G, Neg G where
  add_assoc : ∀ a b c : G, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : G, a + b = b + a
  zero_add : ∀ a : G, 0 + a = a
  add_left_neg : ∀ a : G, -a + a = 0

section FinGroupLemmas

variable {G : Type u} [FinGroup G]

theorem fg_add_zero (a : G) : a + 0 = a := by
  rw [FinGroup.add_comm, FinGroup.zero_add]

theorem fg_add_right_neg (a : G) : a + -a = 0 := by
  rw [FinGroup.add_comm, FinGroup.add_left_neg]

theorem fg_add_left_cancel {a b c : G} (h : a + b = a + c) : b = c := by
  have h1 : -a + (a + b) = -a + (a + c) := congrArg (-a + ·) h
  rw [← FinGroup.add_assoc, ← FinGroup.add_assoc, FinGroup.add_left_neg,
    FinGroup.zero_add, FinGroup.zero_add] at h1
  exact h1

theorem fg_neg_eq_of_add_eq_zero {a b : G} (h : a + b = 0) : -a = b := by
  apply fg_add_left_cancel (a := a)
  rw [fg_add_right_neg, h]

theorem fg_neg_neg (a : G) : -(-a) = a :=
  fg_neg_eq_of_add_eq_zero (FinGroup.add_left_neg a)

theorem fg_neg_zero : -(0 : G) = 0 :=
  fg_neg_eq_of_add_eq_zero (fg_add_zero 0)

theorem fg_neg_add (a b : G) : -(a + b) = -a + -b := by
  apply fg_neg_eq_of_add_eq_zero
  rw [FinGroup.add_assoc, ← FinGroup.add_assoc b (-a) (-b),
    FinGroup.add_comm b (-a), FinGroup.add_assoc (-a) b (-b),
    fg_add_right_neg, fg_add_zero, fg_add_right_neg]

theorem sumFin_fg_add_right {R : Type v} [CommRing R] [DecidableEq G] (a : G) (f : G → R) :
    sumFin (fun x : G => f (x + a)) = sumFin f := by
  apply sumFin_bij (fun x : G => x + a) f
  · intro y
    refine ⟨y + -a, ?_⟩
    rw [FinGroup.add_assoc, FinGroup.add_left_neg, fg_add_zero]
  · intro x1 x2 h
    rw [FinGroup.add_comm x1 a, FinGroup.add_comm x2 a] at h
    exact fg_add_left_cancel h

theorem sumFin_fg_neg {R : Type v} [CommRing R] [DecidableEq G] (f : G → R) :
    sumFin (fun x : G => f (-x)) = sumFin f := by
  apply sumFin_bij (fun x : G => -x) f
  · intro y
    exact ⟨-y, fg_neg_neg y⟩
  · intro x1 x2 h
    have h1 := congrArg (-·) h
    rwa [fg_neg_neg, fg_neg_neg] at h1

end FinGroupLemmas

/-- `FinGroup` instance for modular cyclic groups `Z / (m + 1) Z`. -/
instance instFinGroupFinSucc (m : Nat) : FinGroup (Fin (m + 1)) where
  zero := ⟨0, Nat.succ_pos m⟩
  add a b := ⟨(a.val + b.val) % (m + 1), Nat.mod_lt _ (Nat.succ_pos m)⟩
  neg a := ⟨(m + 1 - a.val) % (m + 1), Nat.mod_lt _ (Nat.succ_pos m)⟩
  add_assoc a b c := by
    apply Fin.ext
    show ((a.val + b.val) % (m + 1) + c.val) % (m + 1) =
      (a.val + (b.val + c.val) % (m + 1)) % (m + 1)
    rw [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
  add_comm a b := by
    apply Fin.ext
    show (a.val + b.val) % (m + 1) = (b.val + a.val) % (m + 1)
    rw [Nat.add_comm]
  zero_add a := by
    apply Fin.ext
    show (0 + a.val) % (m + 1) = a.val
    rw [Nat.zero_add, Nat.mod_eq_of_lt a.isLt]
  add_left_neg a := by
    apply Fin.ext
    show ((m + 1 - a.val) % (m + 1) + a.val) % (m + 1) = 0
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
    have ha : a.val < m + 1 := a.isLt
    have hsum : (m + 1 - a.val) + a.val = m + 1 := Nat.sub_add_cancel (Nat.le_of_lt ha)
    rw [hsum, Nat.mod_self]

/-- Product `FinIndex` instance for `G × H`. -/
private def prodElems {α : Type u} {β : Type v} (xs : List α) (ys : List β) : List (α × β) :=
  match xs with
  | [] => []
  | a :: as => ys.map (fun b => (a, b)) ++ prodElems as ys

private theorem mem_prodElems {α : Type u} {β : Type v}
    {xs : List α} {ys : List β} {a : α} {b : β}
    (ha : a ∈ xs) (hb : b ∈ ys) : (a, b) ∈ prodElems xs ys := by
  induction xs with
  | nil => cases ha
  | cons x xs ih =>
    simp only [prodElems, List.mem_append, List.mem_map]
    cases ha with
    | head _ => exact Or.inl ⟨b, hb, rfl⟩
    | tail _ hxa => exact Or.inr (ih hxa)

private theorem mem_prodElems_fst {α : Type u} {β : Type v}
    {xs : List α} {ys : List β} {p : α × β}
    (hp : p ∈ prodElems xs ys) : p.1 ∈ xs := by
  induction xs with
  | nil => cases hp
  | cons x xs ih =>
    simp only [prodElems, List.mem_append, List.mem_map] at hp
    rcases hp with ⟨b, _, heq⟩ | htail
    · rw [← heq]; exact List.Mem.head xs
    · exact List.Mem.tail x (ih htail)

private theorem nodup_map_inj {α : Type u} {β : Type v}
    (f : α → β) (hinj : ∀ x y, f x = f y → x = y) (xs : List α) (hnd : xs.Nodup) :
    (xs.map f).Nodup := by
  induction xs with
  | nil => exact List.nodup_nil
  | cons a as ih =>
    have hcons := List.nodup_cons.mp hnd
    rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, ih hcons.2⟩
    intro hmem
    rw [List.mem_map] at hmem
    rcases hmem with ⟨x, hx, hfx⟩
    exact hcons.1 ((hinj x a hfx) ▸ hx)

private theorem nodup_prodElems {α : Type u} {β : Type v}
    {xs : List α} {ys : List β} (hx : xs.Nodup) (hy : ys.Nodup) :
    (prodElems xs ys).Nodup := by
  induction xs with
  | nil => exact List.nodup_nil
  | cons a as ih =>
    have hcons := List.nodup_cons.mp hx
    rw [prodElems, List.nodup_append]
    refine ⟨?_, ih hcons.2, ?_⟩
    · exact nodup_map_inj (fun b => (a, b)) (fun b1 b2 h => (Prod.mk.inj h).2) ys hy
    · intro p hp1 q hp2 heq
      rw [List.mem_map] at hp1
      rcases hp1 with ⟨b, _, rfl⟩
      have hq1 : q.1 ∈ as := mem_prodElems_fst hp2
      rw [← heq] at hq1
      exact hcons.1 hq1

instance {α : Type u} {β : Type v} [FinIndex α] [FinIndex β] : FinIndex (α × β) where
  elems := prodElems FinIndex.elems FinIndex.elems
  nodup_elems := nodup_prodElems FinIndex.nodup_elems FinIndex.nodup_elems
  mem_elems p := mem_prodElems (FinIndex.mem_elems p.1) (FinIndex.mem_elems p.2)

instance {G : Type u} {H : Type v} [FinGroup G] [FinGroup H] : FinGroup (G × H) where
  zero := (0, 0)
  add p q := (p.1 + q.1, p.2 + q.2)
  neg p := (-p.1, -p.2)
  add_assoc a b c := Prod.ext (FinGroup.add_assoc a.1 b.1 c.1) (FinGroup.add_assoc a.2 b.2 c.2)
  add_comm a b := Prod.ext (FinGroup.add_comm a.1 b.1) (FinGroup.add_comm a.2 b.2)
  zero_add a := Prod.ext (FinGroup.zero_add a.1) (FinGroup.zero_add a.2)
  add_left_neg a := Prod.ext (FinGroup.add_left_neg a.1) (FinGroup.add_left_neg a.2)

/-! #### Complex Pairs `ComplexPair R` & Eisenstein Integers `Z[ω]` -/

/-- Algebraic complex pair `(re, im)` over any commutative ring `R`. -/
structure ComplexPair (R : Type u) where
  re : R
  im : R
deriving DecidableEq

namespace ComplexPair

variable {R : Type u} [CommRing R]

def add (a b : ComplexPair R) : ComplexPair R := ⟨a.re + b.re, a.im + b.im⟩
def neg (a : ComplexPair R) : ComplexPair R := ⟨-a.re, -a.im⟩
def sub (a b : ComplexPair R) : ComplexPair R := ⟨a.re - b.re, a.im - b.im⟩
def mul (a b : ComplexPair R) : ComplexPair R :=
  ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩
def conj (a : ComplexPair R) : ComplexPair R := ⟨a.re, -a.im⟩
def normSq (a : ComplexPair R) : R := a.re ^ 2 + a.im ^ 2

def ofReal (x : R) : ComplexPair R := ⟨x, 0⟩

def pow (a : ComplexPair R) : Nat → ComplexPair R
  | 0 => ⟨1, 0⟩
  | n + 1 => mul (pow a n) a

instance : Add (ComplexPair R) := ⟨add⟩
instance : Neg (ComplexPair R) := ⟨neg⟩
instance : Sub (ComplexPair R) := ⟨sub⟩
instance : Mul (ComplexPair R) := ⟨mul⟩
instance : Zero (ComplexPair R) := ⟨⟨0, 0⟩⟩
instance : One (ComplexPair R) := ⟨⟨1, 0⟩⟩
instance : Pow (ComplexPair R) Nat := ⟨pow⟩
instance : NatCast (ComplexPair R) := ⟨fun n => ⟨(n : R), 0⟩⟩

omit [CommRing R] in
theorem ext {a b : ComplexPair R} (h1 : a.re = b.re) (h2 : a.im = b.im) : a = b := by
  cases a; cases b; simp only [mk.injEq]; exact ⟨h1, h2⟩

instance : CommRing (ComplexPair R) where
  add_assoc a b c := ext (CommRing.add_assoc _ _ _) (CommRing.add_assoc _ _ _)
  add_comm a b := ext (CommRing.add_comm _ _) (CommRing.add_comm _ _)
  zero_add a := ext (CommRing.zero_add _) (CommRing.zero_add _)
  add_left_neg a := ext (CommRing.add_left_neg _) (CommRing.add_left_neg _)
  sub_eq_add_neg a b := ext (CommRing.sub_eq_add_neg _ _) (CommRing.sub_eq_add_neg _ _)
  mul_assoc a b c := by
    apply ext
    · show (a.re * b.re - a.im * b.im) * c.re - (a.re * b.im + a.im * b.re) * c.im =
        a.re * (b.re * c.re - b.im * c.im) - a.im * (b.re * c.im + b.im * c.re)
      simp only [right_distrib, CommRing.left_distrib, CommRing.sub_eq_add_neg, neg_add, neg_mul, mul_neg]
      ac_rfl
    · show (a.re * b.re - a.im * b.im) * c.im + (a.re * b.im + a.im * b.re) * c.re =
        a.re * (b.re * c.im + b.im * c.re) + a.im * (b.re * c.re - b.im * c.im)
      simp only [right_distrib, CommRing.left_distrib, CommRing.sub_eq_add_neg, neg_mul, mul_neg]
      ac_rfl
  mul_comm a b := by
    apply ext
    · show a.re * b.re - a.im * b.im = b.re * a.re - b.im * a.im
      rw [CommRing.mul_comm a.re b.re, CommRing.mul_comm a.im b.im]
    · show a.re * b.im + a.im * b.re = b.re * a.im + b.im * a.re
      rw [CommRing.mul_comm a.re b.im, CommRing.mul_comm a.im b.re, CommRing.add_comm]
  one_mul a := by
    apply ext
    · show 1 * a.re - 0 * a.im = a.re
      rw [CommRing.one_mul, zero_mul, sub_zero]
    · show 1 * a.im + 0 * a.re = a.im
      rw [CommRing.one_mul, zero_mul, add_zero]
  left_distrib a b c := by
    apply ext
    · show a.re * (b.re + c.re) - a.im * (b.im + c.im) =
        (a.re * b.re - a.im * b.im) + (a.re * c.re - a.im * c.im)
      rw [CommRing.left_distrib, CommRing.left_distrib]
      simp only [CommRing.sub_eq_add_neg]
      rw [neg_add]
      ac_rfl
    · show a.re * (b.im + c.im) + a.im * (b.re + c.re) =
        (a.re * b.im + a.im * b.re) + (a.re * c.im + a.im * c.re)
      rw [CommRing.left_distrib, CommRing.left_distrib]
      ac_rfl
  natCast_zero := ext CommRing.natCast_zero rfl
  natCast_succ n := ext (CommRing.natCast_succ n) (add_zero 0).symm
  pow_zero _ := rfl
  pow_succ _ _ := rfl

theorem mul_conj_self (a : ComplexPair R) : a * conj a = ofReal (normSq a) := by
  apply ext
  · show a.re * a.re - a.im * (-a.im) = a.re ^ 2 + a.im ^ 2
    simp only [mul_neg, CommRing.sub_eq_add_neg, neg_neg, pow_two]
  · show a.re * (-a.im) + a.im * a.re = 0
    rw [mul_neg, CommRing.mul_comm a.im a.re, CommRing.add_left_neg]

theorem conj_add (a b : ComplexPair R) : conj (a + b) = conj a + conj b := by
  apply ext
  · rfl
  · show -(a.im + b.im) = -a.im + -b.im
    exact neg_add a.im b.im

theorem conj_mul (a b : ComplexPair R) : conj (a * b) = conj a * conj b := by
  apply ext
  · show a.re * b.re - a.im * b.im = a.re * b.re - (-a.im) * (-b.im)
    rw [neg_mul_neg]
  · show -(a.re * b.im + a.im * b.re) = a.re * (-b.im) + (-a.im) * b.re
    rw [neg_add, mul_neg, neg_mul]

theorem conj_sumFin {α : Type v} [FinIndex α] (f : α → ComplexPair R) :
    conj (sumFin f) = sumFin (fun x => conj (f x)) := by
  change conj (sumList FinIndex.elems f) = sumList FinIndex.elems (fun x => conj (f x))
  generalize (FinIndex.elems : List α) = xs
  induction xs with
  | nil =>
    apply ext
    · rfl
    · show -(0 : R) = 0; exact neg_zero
  | cons a as ih =>
    simp only [sumList_cons, conj_add, ih]

theorem normSq_nonneg {R : Type u} [LinearOrderedCommRing R] (a : ComplexPair R) :
    0 ≤ normSq a := by
  unfold normSq
  have h := add_le_add (sq_nonneg a.re) (sq_nonneg a.im)
  rwa [CommRing.zero_add] at h

theorem sumFin_re {α : Type v} [FinIndex α] (f : α → ComplexPair R) :
    (sumFin f).re = sumFin (fun x => (f x).re) := by
  change (sumList FinIndex.elems f).re = sumList FinIndex.elems (fun x => (f x).re)
  generalize (FinIndex.elems : List α) = xs
  induction xs with
  | nil => rfl
  | cons a as ih => simp only [sumList_cons, ← ih]; rfl

theorem sumFin_im {α : Type v} [FinIndex α] (f : α → ComplexPair R) :
    (sumFin f).im = sumFin (fun x => (f x).im) := by
  change (sumList FinIndex.elems f).im = sumList FinIndex.elems (fun x => (f x).im)
  generalize (FinIndex.elems : List α) = xs
  induction xs with
  | nil => rfl
  | cons a as ih => simp only [sumList_cons, ← ih]; rfl

theorem ofReal_add (x y : R) : ofReal (x + y) = ofReal x + ofReal y := by
  apply ext
  · rfl
  · show (0 : R) = 0 + 0; rw [add_zero]

theorem ofReal_mul (x y : R) : ofReal (x * y) = ofReal x * ofReal y := by
  apply ext
  · show x * y = x * y - 0 * 0; rw [mul_zero, sub_zero]
  · show (0 : R) = x * 0 + 0 * y; rw [mul_zero, zero_mul, add_zero]

theorem ofReal_sub (x y : R) : ofReal (x - y) = ofReal x - ofReal y := by
  apply ext
  · rfl
  · show (0 : R) = 0 - 0; rw [sub_zero]

theorem ofReal_pow (x : R) (n : Nat) : ofReal (x ^ n) = (ofReal x) ^ n := by
  induction n with
  | zero =>
    apply ext
    · show x ^ 0 = 1; exact CommRing.pow_zero x
    · rfl
  | succ n ih => rw [CommRing.pow_succ, CommRing.pow_succ, ofReal_mul, ih]

theorem ofReal_sumFin {α : Type v} [FinIndex α] (f : α → R) :
    ofReal (sumFin f) = sumFin (fun x => ofReal (f x)) := by
  apply ext
  · rw [sumFin_re]; rfl
  · rw [sumFin_im]
    symm
    exact sumFin_zero

end ComplexPair

/-- Exact Eisenstein integers `Z[ω]` (`a + b*ω`, `ω^2 + ω + 1 = 0`, `ω^3 = 1`). -/
structure Eisenstein where
  a : Int
  b : Int
deriving DecidableEq

namespace Eisenstein

def add (x y : Eisenstein) : Eisenstein := ⟨x.a + y.a, x.b + y.b⟩
def neg (x : Eisenstein) : Eisenstein := ⟨-x.a, -x.b⟩
def sub (x y : Eisenstein) : Eisenstein := ⟨x.a - y.a, x.b - y.b⟩
def mul (x y : Eisenstein) : Eisenstein :=
  ⟨x.a * y.a - x.b * y.b, x.a * y.b + x.b * y.a - x.b * y.b⟩
def pow (x : Eisenstein) : Nat → Eisenstein
  | 0 => ⟨1, 0⟩
  | n + 1 => mul (pow x n) x

def omega : Eisenstein := ⟨0, 1⟩
def conj (x : Eisenstein) : Eisenstein := ⟨x.a - x.b, -x.b⟩

instance : Add Eisenstein := ⟨add⟩
instance : Neg Eisenstein := ⟨neg⟩
instance : Sub Eisenstein := ⟨sub⟩
instance : Mul Eisenstein := ⟨mul⟩
instance : Zero Eisenstein := ⟨⟨0, 0⟩⟩
instance : One Eisenstein := ⟨⟨1, 0⟩⟩
instance : Pow Eisenstein Nat := ⟨pow⟩
instance : NatCast Eisenstein := ⟨fun n => ⟨(n : Int), 0⟩⟩

theorem ext {x y : Eisenstein} (h1 : x.a = y.a) (h2 : x.b = y.b) : x = y := by
  cases x; cases y; simp only [mk.injEq]; exact ⟨h1, h2⟩

instance : CommRing Eisenstein where
  add_assoc x y z := ext (Int.add_assoc _ _ _) (Int.add_assoc _ _ _)
  add_comm x y := ext (Int.add_comm _ _) (Int.add_comm _ _)
  zero_add x := ext (Int.zero_add _) (Int.zero_add _)
  add_left_neg x := ext (Int.add_left_neg _) (Int.add_left_neg _)
  sub_eq_add_neg x y := ext Int.sub_eq_add_neg Int.sub_eq_add_neg
  mul_assoc x y z := by
    apply ext
    · show (x.a * y.a - x.b * y.b) * z.a - (x.a * y.b + x.b * y.a - x.b * y.b) * z.b =
        x.a * (y.a * z.a - y.b * z.b) - x.b * (y.a * z.b + y.b * z.a - y.b * z.b)
      simp only [Int.add_mul, Int.mul_add, Int.sub_eq_add_neg,
        Int.neg_add, Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_assoc]
      ac_rfl
    · show (x.a * y.a - x.b * y.b) * z.b + (x.a * y.b + x.b * y.a - x.b * y.b) * z.a -
          (x.a * y.b + x.b * y.a - x.b * y.b) * z.b =
        x.a * (y.a * z.b + y.b * z.a - y.b * z.b) +
          x.b * (y.a * z.a - y.b * z.b) - x.b * (y.a * z.b + y.b * z.a - y.b * z.b)
      simp only [Int.add_mul, Int.mul_add, Int.sub_eq_add_neg,
        Int.neg_add, Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_assoc]
      have hl : (x.a * (y.a * z.b) + -(x.b * (y.b * z.b))) +
            (x.a * (y.b * z.a) + x.b * (y.a * z.a) + -(x.b * (y.b * z.a))) +
            (-(x.a * (y.b * z.b)) + -(x.b * (y.a * z.b)) + x.b * (y.b * z.b)) =
          x.a * (y.a * z.b) + x.a * (y.b * z.a) + -(x.a * (y.b * z.b)) +
            (x.b * (y.a * z.a) + -(x.b * (y.b * z.b))) +
            (-(x.b * (y.a * z.b)) + -(x.b * (y.b * z.a)) + x.b * (y.b * z.b)) := by ac_rfl
      exact hl
  mul_comm x y := by
    apply ext
    · show x.a * y.a - x.b * y.b = y.a * x.a - y.b * x.b
      rw [Int.mul_comm x.a y.a, Int.mul_comm x.b y.b]
    · show x.a * y.b + x.b * y.a - x.b * y.b = y.a * x.b + y.b * x.a - y.b * x.b
      rw [Int.mul_comm x.a y.b, Int.mul_comm x.b y.a, Int.mul_comm x.b y.b, Int.add_comm (y.b * x.a)]
  one_mul x := by
    apply ext
    · show 1 * x.a - 0 * x.b = x.a; omega
    · show 1 * x.b + 0 * x.a - 0 * x.b = x.b; omega
  left_distrib x y z := by
    apply ext
    · show x.a * (y.a + z.a) - x.b * (y.b + z.b) =
        (x.a * y.a - x.b * y.b) + (x.a * z.a - x.b * z.b)
      simp only [Int.mul_add, Int.sub_eq_add_neg, Int.neg_add]
      ac_rfl
    · show x.a * (y.b + z.b) + x.b * (y.a + z.a) - x.b * (y.b + z.b) =
        (x.a * y.b + x.b * y.a - x.b * y.b) + (x.a * z.b + x.b * z.a - x.b * z.b)
      simp only [Int.mul_add, Int.sub_eq_add_neg, Int.neg_add]
      ac_rfl
  natCast_zero := rfl
  natCast_succ n := by
    apply ext
    · show (Int.ofNat (n + 1)) = Int.ofNat n + 1
      rfl
    · show (0 : Int) = 0 + 0
      omega
  pow_zero _ := rfl
  pow_succ _ _ := rfl

theorem omega_cube : omega ^ 3 = (1 : Eisenstein) := rfl
theorem one_add_omega_add_sq : (1 : Eisenstein) + omega + omega ^ 2 = 0 := rfl

end Eisenstein


/-! ### Section 1: Graded Convolution Algebra & Flat-Top Plateau Heath-Brown `R_tail == 0` (`exp98`) -/

/-- **Theorem 1.1 (`exp98` General `K`-Step Heath-Brown Algebraic Identity over Any Commutative Ring)**:
    Whenever `Lam * U = L` and `E = M * U - 1` in any commutative ring `A`, for every depth `K ≥ 0`:
    `Lam = ∑_{j=1}^K (-1)^{j-1} binom(K, j) M^j U^{j-1} L + (-1)^K Lam E^K`. -/
theorem hb_identity_commRing {A : Type u} [CommRing A]
    {Lam U L M E : A} (hLam : Lam * U = L) (hE : E = M * U - 1) (K : Nat) :
    Lam =
      sumOneTo K (fun j => (-1 : A) ^ (j - 1) * (binom K j : A) * M ^ j * U ^ (j - 1) * L) +
        (-1 : A) ^ K * Lam * E ^ K := by
  have hpart := partition_of_unity_one_sub_pow (M * U) K
  have hmul := congrArg (Lam * ·) hpart
  rw [mul_one, CommRing.left_distrib] at hmul
  have hterm :
      Lam * sumOneTo K (fun j => (-1 : A) ^ (j - 1) * (binom K j : A) * (M * U) ^ j) =
        sumOneTo K (fun j => (-1 : A) ^ (j - 1) * (binom K j : A) * M ^ j * U ^ (j - 1) * L) := by
    unfold sumOneTo
    rw [← sumRange_mul_left]
    apply sumRange_congr
    intro i _
    dsimp only
    have hs : i + 1 - 1 = i := Nat.add_sub_cancel i 1
    rw [hs, mul_pow, CommRing.pow_succ U i]
    calc
      Lam * ((-1 : A) ^ i * (binom K (i + 1) : A) * (M ^ (i + 1) * (U ^ i * U)))
          = (-1 : A) ^ i * (binom K (i + 1) : A) * M ^ (i + 1) * U ^ i * (Lam * U) := by ac_rfl
      _ = (-1 : A) ^ i * (binom K (i + 1) : A) * M ^ (i + 1) * U ^ i * L := by rw [hLam]
  have hrem : Lam * (1 - M * U) ^ K = (-1 : A) ^ K * Lam * E ^ K := by
    have hnegE : 1 - M * U = (-1 : A) * E := by
      rw [hE, neg_mul, CommRing.one_mul, neg_sub]
    rw [hnegE, mul_pow]
    ac_rfl
  rw [hterm, hrem] at hmul
  exact hmul

/-- **Theorem 1.2a (`exp98` Exact Depth `K = 2` Expansion)**:
    `Lam = 2 M L - M^2 U L + Lam E^2`. -/
theorem hb_identity_K2 {A : Type u} [CommRing A]
    {Lam U L M E : A} (hLam : Lam * U = L) (hE : E = M * U - 1) :
    Lam = (2 : A) * M * L - M ^ 2 * U * L + Lam * E ^ 2 := by
  have h := hb_identity_commRing hLam hE 2
  calc
    Lam = sumOneTo 2 (fun j => (-1 : A) ^ (j - 1) * (binom 2 j : A) * M ^ j * U ^ (j - 1) * L) +
        (-1 : A) ^ 2 * Lam * E ^ 2 := h
    _ = (2 : A) * M * L - M ^ 2 * U * L + Lam * E ^ 2 := by
        unfold sumOneTo
        rw [sumRange_succ, sumRange_succ, sumRange_zero, CommRing.zero_add]
        dsimp only
        have hb1 : binom 2 1 = 2 := rfl
        have hb2 : binom 2 2 = 1 := rfl
        rw [hb1, hb2, natCast_one, show (1 - 1 : Nat) = 0 from rfl,
          show (2 - 1 : Nat) = 1 from rfl, show (1 + 1 : Nat) = 2 from rfl]
        have hc2 : (Nat.cast 2 : A) = (2 : A) := rfl
        have hM1s : M ^ (Nat.succ 0) = M := pow_one M
        rw [hc2]
        simp only [hM1s, CommRing.pow_zero, pow_one, CommRing.one_mul, mul_one,
          neg_one_sq, neg_mul, CommRing.sub_eq_add_neg]

/-- **Theorem 1.2b (`exp98` Exact Depth `K = 3` Expansion)**:
    `Lam = 3 M L - 3 M^2 U L + M^3 U^2 L - Lam E^3`. -/
theorem hb_identity_K3 {A : Type u} [CommRing A]
    {Lam U L M E : A} (hLam : Lam * U = L) (hE : E = M * U - 1) :
    Lam = (3 : A) * M * L - (3 : A) * M ^ 2 * U * L + M ^ 3 * U ^ 2 * L - Lam * E ^ 3 := by
  have h := hb_identity_commRing hLam hE 3
  calc
    Lam = sumOneTo 3 (fun j => (-1 : A) ^ (j - 1) * (binom 3 j : A) * M ^ j * U ^ (j - 1) * L) +
        (-1 : A) ^ 3 * Lam * E ^ 3 := h
    _ = (3 : A) * M * L - (3 : A) * M ^ 2 * U * L + M ^ 3 * U ^ 2 * L - Lam * E ^ 3 := by
        unfold sumOneTo
        rw [sumRange_succ, sumRange_succ, sumRange_succ, sumRange_zero, CommRing.zero_add]
        dsimp only
        have hb1 : binom 3 1 = 3 := rfl
        have hb2 : binom 3 2 = 3 := rfl
        have hb3 : binom 3 3 = 1 := rfl
        rw [hb1, hb2, hb3, natCast_one, show (1 - 1 : Nat) = 0 from rfl,
          show (2 - 1 : Nat) = 1 from rfl, show (3 - 1 : Nat) = 2 from rfl,
          show (1 + 1 : Nat) = 2 from rfl, show (2 + 1 : Nat) = 3 from rfl]
        have hc3 : (Nat.cast 3 : A) = (3 : A) := rfl
        have hM1s : M ^ (Nat.succ 0) = M := pow_one M
        rw [hc3]
        simp only [hM1s, CommRing.pow_zero, pow_one, CommRing.one_mul, mul_one,
          neg_one_sq, neg_one_cube, neg_mul, CommRing.sub_eq_add_neg]

/-- **Theorem 1.2c (`exp98` Exact Depth `K = 4` Expansion)**:
    `Lam = 4 M L - 6 M^2 U L + 4 M^3 U^2 L - M^4 U^3 L + Lam E^4`. -/
theorem hb_identity_K4 {A : Type u} [CommRing A]
    {Lam U L M E : A} (hLam : Lam * U = L) (hE : E = M * U - 1) :
    Lam = (4 : A) * M * L - (6 : A) * M ^ 2 * U * L + (4 : A) * M ^ 3 * U ^ 2 * L -
      M ^ 4 * U ^ 3 * L + Lam * E ^ 4 := by
  have h := hb_identity_commRing hLam hE 4
  calc
    Lam = sumOneTo 4 (fun j => (-1 : A) ^ (j - 1) * (binom 4 j : A) * M ^ j * U ^ (j - 1) * L) +
        (-1 : A) ^ 4 * Lam * E ^ 4 := h
    _ = (4 : A) * M * L - (6 : A) * M ^ 2 * U * L + (4 : A) * M ^ 3 * U ^ 2 * L -
          M ^ 4 * U ^ 3 * L + Lam * E ^ 4 := by
        unfold sumOneTo
        rw [sumRange_succ, sumRange_succ, sumRange_succ, sumRange_succ, sumRange_zero, CommRing.zero_add]
        dsimp only
        have hb1 : binom 4 1 = 4 := rfl
        have hb2 : binom 4 2 = 6 := rfl
        have hb3 : binom 4 3 = 4 := rfl
        have hb4 : binom 4 4 = 1 := rfl
        rw [hb1, hb2, hb3, hb4, natCast_one, show (1 - 1 : Nat) = 0 from rfl,
          show (2 - 1 : Nat) = 1 from rfl, show (3 - 1 : Nat) = 2 from rfl,
          show (4 - 1 : Nat) = 3 from rfl, show (1 + 1 : Nat) = 2 from rfl,
          show (2 + 1 : Nat) = 3 from rfl, show (3 + 1 : Nat) = 4 from rfl]
        have hc4 : (Nat.cast 4 : A) = (4 : A) := rfl
        have hc6 : (Nat.cast 6 : A) = (6 : A) := rfl
        have hM1s : M ^ (Nat.succ 0) = M := pow_one M
        rw [hc4, hc6]
        simp only [hM1s, CommRing.pow_zero, pow_one, CommRing.one_mul, mul_one,
          neg_one_sq, neg_one_cube, neg_one_pow_four, neg_mul, CommRing.sub_eq_add_neg]

/-- **Theorem 1.2d (`exp98` Exact Depth `K = 5` Expansion)**:
    `Lam = 5 M L - 10 M^2 U L + 10 M^3 U^2 L - 5 M^4 U^3 L + M^5 U^4 L - Lam E^5`. -/
theorem hb_identity_K5 {A : Type u} [CommRing A]
    {Lam U L M E : A} (hLam : Lam * U = L) (hE : E = M * U - 1) :
    Lam = (5 : A) * M * L - (10 : A) * M ^ 2 * U * L + (10 : A) * M ^ 3 * U ^ 2 * L -
      (5 : A) * M ^ 4 * U ^ 3 * L + M ^ 5 * U ^ 4 * L - Lam * E ^ 5 := by
  have h := hb_identity_commRing hLam hE 5
  calc
    Lam = sumOneTo 5 (fun j => (-1 : A) ^ (j - 1) * (binom 5 j : A) * M ^ j * U ^ (j - 1) * L) +
        (-1 : A) ^ 5 * Lam * E ^ 5 := h
    _ = (5 : A) * M * L - (10 : A) * M ^ 2 * U * L + (10 : A) * M ^ 3 * U ^ 2 * L -
          (5 : A) * M ^ 4 * U ^ 3 * L + M ^ 5 * U ^ 4 * L - Lam * E ^ 5 := by
        unfold sumOneTo
        rw [sumRange_succ, sumRange_succ, sumRange_succ, sumRange_succ, sumRange_succ,
          sumRange_zero, CommRing.zero_add]
        dsimp only
        have hb1 : binom 5 1 = 5 := rfl
        have hb2 : binom 5 2 = 10 := rfl
        have hb3 : binom 5 3 = 10 := rfl
        have hb4 : binom 5 4 = 5 := rfl
        have hb5 : binom 5 5 = 1 := rfl
        rw [hb1, hb2, hb3, hb4, hb5, natCast_one, show (1 - 1 : Nat) = 0 from rfl,
          show (2 - 1 : Nat) = 1 from rfl, show (3 - 1 : Nat) = 2 from rfl,
          show (4 - 1 : Nat) = 3 from rfl, show (5 - 1 : Nat) = 4 from rfl,
          show (1 + 1 : Nat) = 2 from rfl, show (2 + 1 : Nat) = 3 from rfl,
          show (3 + 1 : Nat) = 4 from rfl, show (4 + 1 : Nat) = 5 from rfl]
        have hc5 : (Nat.cast 5 : A) = (5 : A) := rfl
        have hc10 : (Nat.cast 10 : A) = (10 : A) := rfl
        have hM1s : M ^ (Nat.succ 0) = M := pow_one M
        rw [hc5, hc10]
        simp only [hM1s, CommRing.pow_zero, pow_one, CommRing.one_mul, mul_one,
          neg_one_sq, neg_one_cube, neg_one_pow_four, neg_one_pow_five,
          neg_mul, CommRing.sub_eq_add_neg]

/-! #### 1A: Additive / Degree-Graded Convolution `aconv` & Flat-Top Plateau `R_tail == 0` -/

/-- Degree-graded Cauchy convolution `(f * g)(n) = ∑_{i=0}^n f(i) g(n - i)`. -/
def aconv {R : Type u} [Mul R] [Add R] [Zero R] (f g : Nat → R) (n : Nat) : R :=
  sumRange (n + 1) (fun i => f i * g (n - i))

/-- Additive identity element `aeps(n) = 1_{n = 0}`. -/
def aeps {R : Type u} [Zero R] [One R] (n : Nat) : R :=
  if n = 0 then 1 else 0

/-- Iterated additive convolution power `f^{*K}`. -/
def apow {R : Type u} [Mul R] [Add R] [Zero R] [One R] (f : Nat → R) : Nat → (Nat → R)
  | 0 => aeps
  | K + 1 => aconv (apow f K) f

section AConvAlgebra

variable {R : Type u} [CommRing R]

theorem aconv_eq_double_sum (f g : Nat → R) (n : Nat) :
    aconv f g n =
      sumRange (n + 1) (fun i => sumRange (n + 1) (fun j => if i + j = n then f i * g j else 0)) := by
  unfold aconv
  apply sumRange_congr
  intro i hi
  have hsub :
      sumRange (n + 1) (fun j => if i + j = n then f i * g j else 0) =
        sumRange (n + 1) (fun j => if j = n - i then f i * g j else 0) := by
    apply sumRange_congr
    intro j _
    by_cases h1 : i + j = n
    · have h2 : j = n - i := by omega
      rw [ite_eq_left h1, ite_eq_left h2]
    · have h2 : j ≠ n - i := by omega
      rw [ite_eq_right h1, ite_eq_right h2]
  rw [hsub, sumRange_ite_eq]
  have hlt : n - i < n + 1 := by omega
  rw [ite_eq_left hlt]

/-- **Theorem 1.3 (`aconv` Commutativity)**. -/
theorem aconv_comm (f g : Nat → R) (n : Nat) : aconv f g n = aconv g f n := by
  rw [aconv_eq_double_sum, aconv_eq_double_sum, sumRange_comm]
  apply sumRange_congr
  intro j _
  apply sumRange_congr
  intro i _
  rw [Nat.add_comm i j, CommRing.mul_comm]

private theorem aconv_triple_sum (f g h : Nat → R) (n : Nat) :
    aconv (aconv f g) h n =
      sumRange (n + 1) (fun a => sumRange (n + 1) (fun b => sumRange (n + 1) (fun c =>
        if a + b + c = n then f a * g b * h c else 0))) := by
  unfold aconv
  have hleft :
      sumRange (n + 1) (fun m => (sumRange (m + 1) (fun a => sumRange (m + 1) (fun b =>
        if a + b = m then f a * g b else 0))) * h (n - m)) =
        sumRange (n + 1) (fun m => sumRange (n + 1) (fun a => sumRange (n + 1) (fun b =>
          if a + b = m then f a * g b * h (n - m) else 0))) := by
    apply sumRange_congr
    intro m hm
    rw [← sumRange_mul_right]
    rw [sumRange_mono_zero (m := m + 1) (M := n + 1) (by omega)]
    · apply sumRange_congr
      intro a _
      rw [← sumRange_mul_right]
      rw [sumRange_mono_zero (m := m + 1) (M := n + 1) (by omega)]
      · apply sumRange_congr
        intro b _
        by_cases hab : a + b = m
        · simp [hab]
        · simp [hab, zero_mul]
      · intro b hb1 _
        have hne : a + b ≠ m := by omega
        simp [hne, zero_mul]
    · intro a ha1 _
      rw [sumRange_eq_zero_of_all_zero (m + 1) _ (fun b _ => by
        have hne : a + b ≠ m := by omega
        simp [hne]), zero_mul]
  have hconv :
      sumRange (n + 1) (fun m => aconv f g m * h (n - m)) =
        sumRange (n + 1) (fun m => sumRange (n + 1) (fun a => sumRange (n + 1) (fun b =>
          if a + b = m then f a * g b * h (n - m) else 0))) := by
    have hstep : sumRange (n + 1) (fun m => aconv f g m * h (n - m)) =
        sumRange (n + 1) (fun m => (sumRange (m + 1) (fun a => sumRange (m + 1) (fun b =>
          if a + b = m then f a * g b else 0))) * h (n - m)) := by
      apply sumRange_congr; intro m _; rw [aconv_eq_double_sum]
    rw [hstep, hleft]
  show sumRange (n + 1) (fun m => aconv f g m * h (n - m)) = _
  rw [hconv]
  rw [sumRange_comm (n + 1) (n + 1)]
  apply sumRange_congr
  intro a _
  rw [sumRange_comm (n + 1) (n + 1)]
  apply sumRange_congr
  intro b _
  have hm :
      sumRange (n + 1) (fun m => if a + b = m then f a * g b * h (n - m) else 0) =
        if a + b ≤ n then f a * g b * h (n - (a + b)) else 0 := by
    have hswap :
        sumRange (n + 1) (fun m => if a + b = m then f a * g b * h (n - m) else 0) =
          sumRange (n + 1) (fun m => if m = a + b then f a * g b * h (n - m) else 0) :=
      sumRange_congr (n + 1) (fun m _ => by
        by_cases h1 : a + b = m
        · have h2 : m = a + b := h1.symm
          rw [ite_eq_left h1, ite_eq_left h2]
        · have h2 : m ≠ a + b := fun h => h1 h.symm
          rw [ite_eq_right h1, ite_eq_right h2])
    rw [hswap, sumRange_ite_eq]
    by_cases hle : a + b ≤ n
    · have hlt : a + b < n + 1 := by omega
      rw [ite_eq_left hle, ite_eq_left hlt]
    · have hnlt : ¬ a + b < n + 1 := by omega
      rw [ite_eq_right hle, ite_eq_right hnlt]
  have hc :
      sumRange (n + 1) (fun c => if a + b + c = n then f a * g b * h c else 0) =
        if a + b ≤ n then f a * g b * h (n - (a + b)) else 0 := by
    by_cases hle : a + b ≤ n
    · have hswap' :
          sumRange (n + 1) (fun c => if a + b + c = n then f a * g b * h c else 0) =
            sumRange (n + 1) (fun c => if c = n - (a + b) then f a * g b * h c else 0) :=
        sumRange_congr (n + 1) (fun c _ => by
          by_cases h1 : a + b + c = n
          · have h2 : c = n - (a + b) := by omega
            rw [ite_eq_left h1, ite_eq_left h2]
          · have h2 : c ≠ n - (a + b) := by omega
            rw [ite_eq_right h1, ite_eq_right h2])
      rw [hswap', sumRange_ite_eq]
      have hlt : n - (a + b) < n + 1 := by omega
      rw [ite_eq_left hle, ite_eq_left hlt]
    · rw [ite_eq_right hle]
      apply sumRange_eq_zero_of_all_zero
      intro c _
      have hne : a + b + c ≠ n := by omega
      rw [ite_eq_right hne]
  rw [hm, hc]

/-- **Theorem 1.4 (`aconv` Associativity)**. -/
theorem aconv_assoc (f g h : Nat → R) (n : Nat) :
    aconv (aconv f g) h n = aconv f (aconv g h) n := by
  rw [aconv_triple_sum]
  have hswap1 : aconv f (aconv g h) n = aconv (aconv h g) f n := by
    rw [aconv_comm f (aconv g h) n]
    show sumRange (n + 1) (fun i => aconv g h i * f (n - i)) =
      sumRange (n + 1) (fun i => aconv h g i * f (n - i))
    apply sumRange_congr; intro i _
    rw [aconv_comm g h i]
  have hperm :
      aconv (aconv h g) f n =
        sumRange (n + 1) (fun a => sumRange (n + 1) (fun b => sumRange (n + 1) (fun c =>
          if c + b + a = n then h c * g b * f a else 0))) := by
    rw [aconv_triple_sum]
    rw [sumRange_comm (n + 1) (n + 1)]
    have hba :
        sumRange (n + 1) (fun b => sumRange (n + 1) (fun c =>
            sumRange (n + 1) (fun a => if c + b + a = n then h c * g b * f a else 0))) =
          sumRange (n + 1) (fun b => sumRange (n + 1) (fun a =>
            sumRange (n + 1) (fun c => if c + b + a = n then h c * g b * f a else 0))) := by
      apply sumRange_congr; intro b _
      exact sumRange_comm (n + 1) (n + 1) _
    rw [hba, sumRange_comm (n + 1) (n + 1)]
  rw [hswap1, hperm]
  apply sumRange_congr; intro a _
  apply sumRange_congr; intro b _
  apply sumRange_congr; intro c _
  have hadd : c + b + a = a + b + c := by omega
  rw [hadd]
  by_cases heq : a + b + c = n
  · rw [ite_eq_left heq, ite_eq_left heq]; ac_rfl
  · rw [ite_eq_right heq, ite_eq_right heq]

/-- **Theorem 1.5 (`aeps` Left/Right Unit for `aconv`)**. -/
theorem aconv_eps_left (f : Nat → R) (n : Nat) : aconv aeps f n = f n := by
  unfold aconv aeps
  rw [sumRange_succ_left]
  simp only [ite_true, CommRing.one_mul, Nat.sub_zero]
  have hrest : sumRange n (fun i => (if i + 1 = 0 then (1 : R) else 0) * f (n - (i + 1))) = 0 := by
    apply sumRange_eq_zero_of_all_zero
    intro i _
    have hne : i + 1 ≠ 0 := by omega
    rw [ite_eq_right hne, zero_mul]
  rw [hrest, add_zero]

theorem aconv_eps_right (f : Nat → R) (n : Nat) : aconv f aeps n = f n := by
  rw [aconv_comm, aconv_eps_left]

theorem aconv_add_left (f g h : Nat → R) (n : Nat) :
    aconv (fun k => f k + g k) h n = aconv f h n + aconv g h n := by
  unfold aconv
  rw [← sumRange_add]
  apply sumRange_congr
  intro i _
  exact right_distrib (f i) (g i) (h (n - i))

theorem aconv_add_right (f g h : Nat → R) (n : Nat) :
    aconv f (fun k => g k + h k) n = aconv f g n + aconv f h n := by
  rw [aconv_comm f, aconv_add_left, aconv_comm f g, aconv_comm f h]

/-- Graded additive formal series algebra `(ASeries R, +, aconv)`. -/
structure ASeries (R : Type u) where
  coeff : Nat → R

omit [CommRing R] in
theorem ASeries.ext {f g : ASeries R} (h : ∀ n, f.coeff n = g.coeff n) : f = g := by
  cases f; cases g; simp only [ASeries.mk.injEq]; exact funext h

instance : CommRing (ASeries R) where
  add f g := ⟨fun n => f.coeff n + g.coeff n⟩
  mul f g := ⟨aconv f.coeff g.coeff⟩
  neg f := ⟨fun n => -(f.coeff n)⟩
  sub f g := ⟨fun n => f.coeff n - g.coeff n⟩
  zero := ⟨fun _ => 0⟩
  one := ⟨aeps⟩
  pow f K := ⟨apow f.coeff K⟩
  natCast k := ⟨fun n => if n = 0 then (k : R) else 0⟩
  add_assoc f g h := ASeries.ext (fun n => CommRing.add_assoc _ _ _)
  add_comm f g := ASeries.ext (fun n => CommRing.add_comm _ _)
  zero_add f := ASeries.ext (fun n => CommRing.zero_add _)
  add_left_neg f := ASeries.ext (fun n => CommRing.add_left_neg _)
  sub_eq_add_neg f g := ASeries.ext (fun n => CommRing.sub_eq_add_neg _ _)
  mul_assoc f g h := ASeries.ext (fun n => aconv_assoc f.coeff g.coeff h.coeff n)
  mul_comm f g := ASeries.ext (fun n => aconv_comm f.coeff g.coeff n)
  one_mul f := ASeries.ext (fun n => aconv_eps_left f.coeff n)
  left_distrib f g h := ASeries.ext (fun n => aconv_add_right f.coeff g.coeff h.coeff n)
  natCast_zero := ASeries.ext (fun n => by
    show (if n = 0 then (Nat.cast 0 : R) else 0) = 0
    by_cases hn : n = 0 <;> simp [hn, CommRing.natCast_zero])
  natCast_succ k := ASeries.ext (fun n => by
    show (if n = 0 then (Nat.cast (k + 1) : R) else 0) =
      (if n = 0 then (Nat.cast k : R) else 0) + (if n = 0 then 1 else 0)
    by_cases hn : n = 0 <;> simp [hn, CommRing.natCast_succ, add_zero])
  pow_zero f := rfl
  pow_succ f K := rfl

private def aconst {R : Type u} [Zero R] (c : R) : ASeries R :=
  ⟨fun k => if k = 0 then c else 0⟩

private theorem aconst_mul {R : Type u} [CommRing R] (c : R) (s : ASeries R) (n : Nat) :
    (aconst c * s).coeff n = c * s.coeff n := by
  show aconv (fun k => if k = 0 then c else 0) s.coeff n = c * s.coeff n
  unfold aconv
  rw [sumRange_succ_left]
  simp only [ite_true, Nat.sub_zero]
  have hz : sumRange n (fun t => (if t + 1 = 0 then c else 0) * s.coeff (n - (t + 1))) = 0 := by
    apply sumRange_eq_zero_of_all_zero; intro t _
    have hne : t + 1 ≠ 0 := by omega
    rw [ite_eq_right hne, zero_mul]
  rw [hz, add_zero]

private theorem neg_one_pow_ASeries {R : Type u} [CommRing R] (k : Nat) :
    ((-1 : ASeries R) ^ k) = aconst ((-1 : R) ^ k) := by
  induction k with
  | zero =>
    apply ASeries.ext; intro t
    change aeps t = (aconst ((-1 : R) ^ 0)).coeff t
    rw [CommRing.pow_zero]
    rfl
  | succ k ih =>
    apply ASeries.ext; intro t
    rw [CommRing.pow_succ, ih, CommRing.mul_comm]
    have hneg1 : (-1 : ASeries R) = aconst (-1 : R) := by
      apply ASeries.ext; intro m
      change -(aeps m) = (aconst (-1 : R)).coeff m
      by_cases hm : m = 0
      · subst hm; rfl
      · simp [aeps, aconst, hm, neg_zero]
    rw [hneg1, aconst_mul]
    by_cases ht : t = 0
    · subst ht; simp [aconst, CommRing.pow_succ, CommRing.mul_comm]
    · simp [aconst, ht, mul_zero]

private theorem sumRange_ASeries_coeff {R : Type u} [CommRing R]
    (m n : Nat) (F : Nat → ASeries R) :
    (sumRange m F).coeff n = sumRange m (fun i => (F i).coeff n) := by
  induction m with
  | zero => rfl
  | succ m ih =>
    rw [sumRange_succ, sumRange_succ]
    change (sumRange m F).coeff n + (F m).coeff n = _
    rw [ih]

/-- **Theorem 1.6 (`exp98` Degree-Graded Heath-Brown Identity for `aconv`)**:
    Over `Nat → R` with degree-graded Cauchy convolution, if `aconv Lam U = L` and
    `E = aconv M U - aeps`, then for every depth `K` and degree `n`:
    `Lam(n)` equals the `K`-step Type-I expansion plus `(-1)^K (aconv Lam (apow E K))(n)`. -/
theorem aconv_heath_brown_identity (Lam U L M E : Nat → R)
    (hLam : ∀ n, aconv Lam U n = L n)
    (hE : ∀ n, E n = aconv M U n - aeps n) (K n : Nat) :
    Lam n =
      sumOneTo K (fun j =>
        (-1 : R) ^ (j - 1) * (binom K j : R) *
          aconv (aconv (apow M j) (apow U (j - 1))) L n) +
        (-1 : R) ^ K * aconv Lam (apow E K) n := by
  let sLam : ASeries R := ⟨Lam⟩
  let sU : ASeries R := ⟨U⟩
  let sL : ASeries R := ⟨L⟩
  let sM : ASeries R := ⟨M⟩
  let sE : ASeries R := ⟨E⟩
  have hA := hb_identity_commRing (A := ASeries R)
    (Lam := sLam) (U := sU) (L := sL) (M := sM) (E := sE)
    (ASeries.ext hLam) (ASeries.ext hE) K
  have hn := congrArg (fun s : ASeries R => s.coeff n) hA
  have hsum :
      (sumOneTo K (fun j =>
          (-1 : ASeries R) ^ (j - 1) * (binom K j : ASeries R) *
            sM ^ j * sU ^ (j - 1) * sL)).coeff n =
        sumOneTo K (fun j =>
          (-1 : R) ^ (j - 1) * (binom K j : R) *
            aconv (aconv (apow M j) (apow U (j - 1))) L n) := by
    unfold sumOneTo
    rw [sumRange_ASeries_coeff]
    apply sumRange_congr
    intro i _
    dsimp only
    have hnat : (Nat.cast (binom K (i + 1)) : ASeries R) = aconst (binom K (i + 1) : R) := rfl
    have hsc : ((-1 : ASeries R) ^ (i + 1 - 1) * (Nat.cast (binom K (i + 1)) : ASeries R)) =
        aconst ((-1 : R) ^ (i + 1 - 1) * (binom K (i + 1) : R)) := by
      rw [neg_one_pow_ASeries, hnat]
      apply ASeries.ext; intro m
      rw [aconst_mul]
      by_cases hm : m = 0
      · subst hm; rfl
      · simp [aconst, hm, mul_zero]
    have hreassoc :
        (-1 : ASeries R) ^ (i + 1 - 1) * (binom K (i + 1) : ASeries R) *
            sM ^ (i + 1) * sU ^ (i + 1 - 1) * sL =
          ((-1 : ASeries R) ^ (i + 1 - 1) * (binom K (i + 1) : ASeries R)) *
            ((sM ^ (i + 1) * sU ^ (i + 1 - 1)) * sL) := by
      calc
        ((((-1 : ASeries R) ^ (i + 1 - 1) * (binom K (i + 1) : ASeries R)) *
              sM ^ (i + 1)) * sU ^ (i + 1 - 1)) * sL
            = (((-1 : ASeries R) ^ (i + 1 - 1) * (binom K (i + 1) : ASeries R)) *
                (sM ^ (i + 1) * sU ^ (i + 1 - 1))) * sL := by
                rw [CommRing.mul_assoc _ (sM ^ (i + 1)) (sU ^ (i + 1 - 1))]
        _ = ((-1 : ASeries R) ^ (i + 1 - 1) * (binom K (i + 1) : ASeries R)) *
              ((sM ^ (i + 1) * sU ^ (i + 1 - 1)) * sL) :=
              CommRing.mul_assoc _ _ sL
    rw [hreassoc, hsc, aconst_mul]
    rfl
  have htail :
      ((-1 : ASeries R) ^ K * sLam * sE ^ K).coeff n =
        (-1 : R) ^ K * aconv Lam (apow E K) n := by
    rw [CommRing.mul_assoc ((-1 : ASeries R) ^ K) sLam (sE ^ K),
      neg_one_pow_ASeries, aconst_mul]
    rfl
  have hadd_c : ∀ (x y : ASeries R), (x + y).coeff n = x.coeff n + y.coeff n := fun _ _ => rfl
  change Lam n = _ at hn
  rw [hadd_c, hsum, htail] at hn
  exact hn

/-- **Theorem 1.7 (`exp98` Flat-Top Plateau `E(d) = 0` Lemma for Degree Grading)**:
    If `η(d) = 1` for all `d ≤ z1` and `μ * U = ε` up to degree `z1`, then
    `E = M_η * U - ε` vanishes identically for all `d ≤ z1`. -/
theorem aconv_plateau_E_vanishes (mu eta U : Nat → R) (z1 : Nat)
    (heta : ∀ d, d ≤ z1 → eta d = 1)
    (hmob : ∀ d, d ≤ z1 → aconv mu U d = aeps d) :
    ∀ d, d ≤ z1 → aconv (fun k => mu k * eta k) U d - aeps d = 0 := by
  intro d hd
  have hconv : aconv (fun k => mu k * eta k) U d = aconv mu U d := by
    unfold aconv
    apply sumRange_congr
    intro i hi
    have hle : i ≤ z1 := by omega
    dsimp only
    rw [heta i hle, mul_one]
  rw [hconv, hmob d hd, sub_self]

/-- **Theorem 1.8 (`exp98` Additive/Degree-Graded Plateau Vanishing `E^{*K}(n) = 0`)**:
    If `E(d) = 0` for all `d ≤ z1`, then `apow E K n = 0` for all `n < K * (z1 + 1)`. -/
theorem aconv_apow_eq_zero_of_plateau (E : Nat → R) (z1 : Nat)
    (hplat : ∀ d, d ≤ z1 → E d = 0) :
    ∀ K n : Nat, n < K * (z1 + 1) → apow E K n = 0 := by
  intro K
  induction K with
  | zero =>
    intro n hn
    omega
  | succ K ih =>
    intro n hn
    show aconv (apow E K) E n = 0
    unfold aconv
    apply sumRange_eq_zero_of_all_zero
    intro i hi
    by_cases hlt : i < K * (z1 + 1)
    · rw [ih i hlt, zero_mul]
    · have hsub : n - i ≤ z1 := by
        have hmul : (K + 1) * (z1 + 1) = K * (z1 + 1) + (z1 + 1) := by
          rw [Nat.add_mul, Nat.one_mul]
        omega
      rw [hplat (n - i) hsub, mul_zero]

/-- **Theorem 1.9 (`exp98` `F_q[T]` Flat-Top `R_tail == 0` Theorem)**:
    Under flat-top plateau `(∀ d ≤ z1, E d = 0)`, the Heath-Brown remainder
    `R_tail(n) = (-1)^K * (aconv Lam (apow E K))(n)` vanishes identically for all `n < K * (z1 + 1)`. -/
theorem aconv_Rtail_eq_zero_of_plateau (Lam E : Nat → R) (z1 K n : Nat)
    (hplat : ∀ d, d ≤ z1 → E d = 0) (hn : n < K * (z1 + 1)) :
    (-1 : R) ^ K * aconv Lam (apow E K) n = 0 := by
  have hconv : aconv Lam (apow E K) n = 0 := by
    unfold aconv
    apply sumRange_eq_zero_of_all_zero
    intro i hi
    have hlt : n - i < K * (z1 + 1) := by omega
    rw [aconv_apow_eq_zero_of_plateau E z1 hplat K (n - i) hlt, mul_zero]
  rw [hconv, mul_zero]

/-- **Theorem 1.10 (`exp98` `F_q[T]` Boundary-Sharp `R_tail == 0` at `z1 = floor(n/K)` and `Lam 0 = 0`)**:
    1) When `Lam 0 = 0`, `R_tail(n) = 0` holds up to `n ≤ K * (z1 + 1)`;
    2) For `0 < K` and `z1 = n / K`, `n < K * (z1 + 1)` holds automatically, forcing `R_tail(n) = 0`. -/
theorem aconv_Rtail_eq_zero_of_plateau_le (Lam E : Nat → R) (z1 K n : Nat)
    (hLam0 : Lam 0 = 0) (hplat : ∀ d, d ≤ z1 → E d = 0) (hn : n ≤ K * (z1 + 1)) :
    (-1 : R) ^ K * aconv Lam (apow E K) n = 0 := by
  have hconv : aconv Lam (apow E K) n = 0 := by
    unfold aconv
    apply sumRange_eq_zero_of_all_zero
    intro i hi
    by_cases hi0 : i = 0
    · subst hi0; rw [hLam0, zero_mul]
    · have hlt : n - i < K * (z1 + 1) := by omega
      rw [aconv_apow_eq_zero_of_plateau E z1 hplat K (n - i) hlt, mul_zero]
  rw [hconv, mul_zero]

theorem aconv_flattop_Rtail_zero_at_floor (Lam E : Nat → R) (K n : Nat) (hK : 0 < K)
    (hplat : ∀ d, d ≤ n / K → E d = 0) :
    (-1 : R) ^ K * aconv Lam (apow E K) n = 0 := by
  have hlt : n < K * (n / K + 1) := by
    have hdiv := Nat.div_add_mod n K
    have hmod : n % K < K := Nat.mod_lt n hK
    rw [Nat.mul_add, Nat.mul_one]
    omega
  exact aconv_Rtail_eq_zero_of_plateau Lam E (n / K) K n hplat hlt

end AConvAlgebra

/-! #### 1B: Multiplicative Dirichlet Convolution `dconv` & `Z` Flat-Top Plateau `R_tail == 0` -/

/-- Multiplicative Dirichlet convolution on positive integers (`n ≥ 1`), zero at `n = 0`. -/
def dconv {R : Type u} [Mul R] [Add R] [Zero R] (f g : Nat → R) (n : Nat) : R :=
  if n = 0 then 0
  else sumRange (n + 1) (fun a => sumRange (n + 1) (fun b => if a * b = n then f a * g b else 0))

/-- Dirichlet unit `deps(n) = 1_{n = 1}`. -/
def deps {R : Type u} [Zero R] [One R] (n : Nat) : R :=
  if n = 1 then 1 else 0

/-- Iterated Dirichlet convolution power `f^{*K}`. -/
def dpow {R : Type u} [Mul R] [Add R] [Zero R] [One R] (f : Nat → R) : Nat → (Nat → R)
  | 0 => deps
  | K + 1 => dconv (dpow f K) f

section DConvAlgebra

variable {R : Type u} [CommRing R]

private theorem mul_eq_iff_div {a b n : Nat} (ha : 1 ≤ a) (hn : 1 ≤ n) :
    a * b = n ↔ n % a = 0 ∧ b = n / a := by
  constructor
  · intro hab
    subst hab
    refine ⟨Nat.mul_mod_right a b, ?_⟩
    exact (Nat.mul_div_cancel_left b ha).symm
  · rintro ⟨hmod, rfl⟩
    have h := Nat.div_add_mod n a
    rw [hmod, Nat.add_zero] at h
    exact h

/-- **Theorem 1.11 (`dconv` Equivalence to Divisor Sum `∑_{d ∣ n} f(d) g(n / d)`)**. -/
theorem dconv_eq_div_sum (f g : Nat → R) {n : Nat} (hn : 1 ≤ n) :
    dconv f g n =
      sumRange (n + 1) (fun d => if d = 0 then 0 else if n % d = 0 then f d * g (n / d) else 0) := by
  unfold dconv
  have hne0 : n ≠ 0 := by omega
  rw [ite_eq_right hne0]
  apply sumRange_congr
  intro a ha
  by_cases ha0 : a = 0
  · subst ha0
    simp only [ite_true, Nat.zero_mul]
    apply sumRange_eq_zero_of_all_zero
    intro b _
    rw [ite_eq_right hne0.symm]
  · have ha1 : 1 ≤ a := by omega
    rw [ite_eq_right ha0]
    by_cases hmod : n % a = 0
    · rw [ite_eq_left hmod]
      have hswap :
          sumRange (n + 1) (fun b => if a * b = n then f a * g b else 0) =
            sumRange (n + 1) (fun b => if b = n / a then f a * g b else 0) := by
        apply sumRange_congr
        intro b _
        by_cases heq : a * b = n
        · have hb : b = n / a := ((mul_eq_iff_div ha1 hn).mp heq).2
          rw [ite_eq_left heq, ite_eq_left hb]
        · have hb : b ≠ n / a := fun h => heq ((mul_eq_iff_div ha1 hn).mpr ⟨hmod, h⟩)
          rw [ite_eq_right heq, ite_eq_right hb]
      rw [hswap, sumRange_ite_eq]
      have hdiv_le : n / a ≤ n := Nat.div_le_self n a
      have hdiv_lt : n / a < n + 1 := by omega
      rw [ite_eq_left hdiv_lt]
    · rw [ite_eq_right hmod]
      apply sumRange_eq_zero_of_all_zero
      intro b _
      have hne : a * b ≠ n := fun h => hmod ((mul_eq_iff_div ha1 hn).mp h).1
      rw [ite_eq_right hne]

/-- **Theorem 1.12 (`dconv` Commutativity)**. -/
theorem dconv_comm (f g : Nat → R) (n : Nat) : dconv f g n = dconv g f n := by
  unfold dconv
  by_cases hn : n = 0
  · simp [hn]
  · simp only [hn, ite_false]
    rw [sumRange_comm]
    apply sumRange_congr
    intro b _
    apply sumRange_congr
    intro a _
    rw [Nat.mul_comm a b, CommRing.mul_comm]

private theorem dconv_triple_sum (f g h : Nat → R) {n : Nat} (hn : 1 ≤ n) :
    dconv (dconv f g) h n =
      sumRange (n + 1) (fun a => sumRange (n + 1) (fun b => sumRange (n + 1) (fun c =>
        if a * b * c = n then f a * g b * h c else 0))) := by
  unfold dconv
  have hn0 : n ≠ 0 := by omega
  simp only [hn0, ite_false]
  have h1 :
      sumRange (n + 1) (fun d => sumRange (n + 1) (fun c =>
          if d * c = n then
            (if d = 0 then 0 else sumRange (d + 1) (fun a => sumRange (d + 1) (fun b =>
              if a * b = d then f a * g b else 0))) * h c
          else 0)) =
        sumRange (n + 1) (fun d => sumRange (n + 1) (fun c =>
          sumRange (n + 1) (fun a => sumRange (n + 1) (fun b =>
            if d * c = n ∧ a * b = d then f a * g b * h c else 0)))) := by
    apply sumRange_congr
    intro d hd
    apply sumRange_congr
    intro c hc
    by_cases hdc : d * c = n
    · have hd0 : d ≠ 0 := by intro hz; subst hz; simp at hdc; omega
      have hc0 : c ≠ 0 := by intro hz; subst hz; simp at hdc; omega
      have hd_le : d ≤ n := by rw [← hdc]; exact Nat.le_mul_of_pos_right d (by omega)
      rw [ite_eq_left hdc, ite_eq_right hd0]
      rw [← sumRange_mul_right, sumRange_mono_zero (m := d + 1) (M := n + 1) (by omega)]
      · apply sumRange_congr
        intro a _
        rw [← sumRange_mul_right, sumRange_mono_zero (m := d + 1) (M := n + 1) (by omega)]
        · apply sumRange_congr
          intro b _
          by_cases hab : a * b = d
          · rw [ite_eq_left hab, ite_eq_left ⟨hdc, hab⟩]
          · rw [ite_eq_right hab, ite_eq_right (fun ⟨_, h⟩ => hab h), zero_mul]
        · intro b hb1 _
          have hne : a * b ≠ d := by
            intro h
            have ha0 : a ≠ 0 := by intro hz; subst hz; simp at h; omega
            have hle : b ≤ a * b := Nat.le_mul_of_pos_left b (by omega)
            omega
          rw [ite_eq_right hne, zero_mul]
      · intro a ha1 _
        have hz : sumRange (d + 1) (fun b => if a * b = d then f a * g b else 0) = 0 := by
          apply sumRange_eq_zero_of_all_zero
          intro b _
          have hne : a * b ≠ d := by
            intro h
            have hb0 : b ≠ 0 := by intro hz; subst hz; simp at h; omega
            have hle : a ≤ a * b := Nat.le_mul_of_pos_right a (by omega)
            omega
          rw [ite_eq_right hne]
        rw [hz, zero_mul]
    · rw [ite_eq_right hdc]
      symm
      apply sumRange_eq_zero_of_all_zero; intro a _
      apply sumRange_eq_zero_of_all_zero; intro b _
      rw [ite_eq_right (fun ⟨h, _⟩ => hdc h)]
  have hsw1 :
      sumRange (n + 1) (fun d => sumRange (n + 1) (fun c =>
          sumRange (n + 1) (fun a => sumRange (n + 1) (fun b =>
            if d * c = n ∧ a * b = d then f a * g b * h c else 0)))) =
        sumRange (n + 1) (fun d => sumRange (n + 1) (fun a =>
          sumRange (n + 1) (fun c => sumRange (n + 1) (fun b =>
            if d * c = n ∧ a * b = d then f a * g b * h c else 0)))) :=
    sumRange_congr (n + 1) (fun _ _ => sumRange_comm (n + 1) (n + 1) _)
  rw [h1, hsw1, sumRange_comm (n + 1) (n + 1)]
  apply sumRange_congr
  intro a _
  have hsw2 :
      sumRange (n + 1) (fun d => sumRange (n + 1) (fun c =>
          sumRange (n + 1) (fun b =>
            if d * c = n ∧ a * b = d then f a * g b * h c else 0))) =
        sumRange (n + 1) (fun d => sumRange (n + 1) (fun b =>
          sumRange (n + 1) (fun c =>
            if d * c = n ∧ a * b = d then f a * g b * h c else 0))) :=
    sumRange_congr (n + 1) (fun _ _ => sumRange_comm (n + 1) (n + 1) _)
  rw [hsw2, sumRange_comm (n + 1) (n + 1)]
  apply sumRange_congr
  intro b _
  rw [sumRange_comm (n + 1) (n + 1)]
  apply sumRange_congr
  intro c _
  have hswap :
      sumRange (n + 1) (fun d => if d * c = n ∧ a * b = d then f a * g b * h c else 0) =
        sumRange (n + 1) (fun d => if d = a * b then (if a * b * c = n then f a * g b * h c else 0) else 0) := by
    apply sumRange_congr
    intro d _
    by_cases h1 : d = a * b
    · subst h1
      by_cases h2 : (a * b) * c = n <;> simp [h2]
    · have h1' : ¬ (d * c = n ∧ a * b = d) := fun ⟨_, hh⟩ => h1 hh.symm
      simp [h1, h1']
  rw [hswap, sumRange_ite_eq]
  by_cases hprod : a * b * c = n
  · have hc0 : c ≠ 0 := by intro hz; subst hz; simp at hprod; omega
    have hle : a * b ≤ a * b * c := Nat.le_mul_of_pos_right (a * b) (by omega)
    have hlt : a * b < n + 1 := by omega
    simp [hprod, hlt]
  · simp [hprod]

/-- **Theorem 1.13 (`dconv` Associativity)**. -/
theorem dconv_assoc (f g h : Nat → R) (n : Nat) :
    dconv (dconv f g) h n = dconv f (dconv g h) n := by
  by_cases hn0 : n = 0
  · subst hn0; simp [dconv]
  · have hn : 1 ≤ n := by omega
    rw [dconv_triple_sum f g h hn]
    have hcomm : dconv f (dconv g h) n = dconv (dconv h g) f n := by
      rw [dconv_comm f (dconv g h) n]
      have hg : dconv g h = dconv h g := funext (dconv_comm g h)
      rw [hg]
    have hperm :
        dconv (dconv h g) f n =
          sumRange (n + 1) (fun a => sumRange (n + 1) (fun b => sumRange (n + 1) (fun c =>
            if c * b * a = n then h c * g b * f a else 0))) := by
      rw [dconv_triple_sum h g f hn]
      rw [sumRange_comm (n + 1) (n + 1)]
      have hba :
          sumRange (n + 1) (fun b => sumRange (n + 1) (fun c =>
              sumRange (n + 1) (fun a => if c * b * a = n then h c * g b * f a else 0))) =
            sumRange (n + 1) (fun b => sumRange (n + 1) (fun a =>
              sumRange (n + 1) (fun c => if c * b * a = n then h c * g b * f a else 0))) :=
        sumRange_congr (n + 1) (fun _ _ => sumRange_comm (n + 1) (n + 1) _)
      rw [hba, sumRange_comm (n + 1) (n + 1)]
    rw [hcomm, hperm]
    apply sumRange_congr; intro a _
    apply sumRange_congr; intro b _
    apply sumRange_congr; intro c _
    have hmul : c * b * a = a * b * c := by
      rw [Nat.mul_assoc, Nat.mul_comm c (b * a), Nat.mul_comm b a]
    rw [hmul]
    by_cases heq : a * b * c = n
    · rw [ite_eq_left heq, ite_eq_left heq]; ac_rfl
    · rw [ite_eq_right heq, ite_eq_right heq]

/-- **Theorem 1.14 (`deps` Left/Right Unit for `dconv` on `n ≥ 1`)**. -/
theorem dconv_deps_left (f : Nat → R) {n : Nat} (hn : 1 ≤ n) :
    dconv deps f n = f n := by
  rw [dconv_eq_div_sum deps f hn]
  have h1 :
      sumRange (n + 1) (fun d => if d = 0 then (0 : R) else if n % d = 0 then deps d * f (n / d) else 0) =
        sumRange (n + 1) (fun d => if d = 1 then f n else 0) := by
    apply sumRange_congr
    intro d _
    by_cases hd1 : d = 1
    · subst hd1
      simp [deps, Nat.mod_one, Nat.div_one, CommRing.one_mul]
    · by_cases hd0 : d = 0
      · simp [hd0]
      · simp [hd0, hd1, deps, zero_mul]
  rw [h1, sumRange_ite_eq]
  have hlt : 1 < n + 1 := by omega
  simp only [hlt, ite_true]

theorem dconv_deps_right (f : Nat → R) {n : Nat} (hn : 1 ≤ n) :
    dconv f deps n = f n := by
  rw [dconv_comm, dconv_deps_left f hn]

theorem dconv_add_left (f g h : Nat → R) (n : Nat) :
    dconv (fun k => f k + g k) h n = dconv f h n + dconv g h n := by
  unfold dconv
  by_cases hn : n = 0
  · simp [hn, add_zero]
  · simp only [hn, ite_false]
    rw [← sumRange_add]
    apply sumRange_congr; intro a _
    rw [← sumRange_add]
    apply sumRange_congr; intro b _
    by_cases hab : a * b = n
    · simp [hab, right_distrib]
    · simp [hab, add_zero]

theorem dconv_add_right (f g h : Nat → R) (n : Nat) :
    dconv f (fun k => g k + h k) n = dconv f g n + dconv f h n := by
  rw [dconv_comm f, dconv_add_left, dconv_comm f g, dconv_comm f h]

/-- Dirichlet series supported on positive integers `n ≥ 1` (`coeff 0 = 0`). -/
structure DSeries (R : Type u) [Zero R] where
  coeff : Nat → R
  zero_at_zero : coeff 0 = 0

theorem DSeries.ext {f g : DSeries R} (h : ∀ n, 1 ≤ n → f.coeff n = g.coeff n) : f = g := by
  cases f with | mk fc fz =>
  cases g with | mk gc gz =>
  simp only [DSeries.mk.injEq]
  funext n
  cases n with
  | zero => rw [fz, gz]
  | succ n => exact h (n + 1) (by omega)

private theorem dpow_zero_at_zero (f : Nat → R) (K : Nat) : dpow f K 0 = 0 := by
  cases K with
  | zero => rfl
  | succ K => simp [dpow, dconv]

instance : CommRing (DSeries R) where
  add f g := ⟨fun n => f.coeff n + g.coeff n, by rw [f.zero_at_zero, g.zero_at_zero, add_zero]⟩
  mul f g := ⟨dconv f.coeff g.coeff, by simp [dconv]⟩
  neg f := ⟨fun n => -(f.coeff n), by rw [f.zero_at_zero, neg_zero]⟩
  sub f g := ⟨fun n => f.coeff n - g.coeff n, by rw [f.zero_at_zero, g.zero_at_zero, sub_zero]⟩
  zero := ⟨fun _ => 0, rfl⟩
  one := ⟨deps, rfl⟩
  pow f K := ⟨dpow f.coeff K, dpow_zero_at_zero f.coeff K⟩
  natCast k := ⟨fun n => if n = 1 then (k : R) else 0, rfl⟩
  add_assoc f g h := DSeries.ext (fun n _ => CommRing.add_assoc _ _ _)
  add_comm f g := DSeries.ext (fun n _ => CommRing.add_comm _ _)
  zero_add f := DSeries.ext (fun n _ => CommRing.zero_add _)
  add_left_neg f := DSeries.ext (fun n _ => CommRing.add_left_neg _)
  sub_eq_add_neg f g := DSeries.ext (fun n _ => CommRing.sub_eq_add_neg _ _)
  mul_assoc f g h := DSeries.ext (fun n _ => dconv_assoc f.coeff g.coeff h.coeff n)
  mul_comm f g := DSeries.ext (fun n _ => dconv_comm f.coeff g.coeff n)
  one_mul f := DSeries.ext (fun n hn => dconv_deps_left f.coeff hn)
  left_distrib f g h := DSeries.ext (fun n _ => dconv_add_right f.coeff g.coeff h.coeff n)
  natCast_zero := DSeries.ext (fun n _ => by
    show (if n = 1 then (Nat.cast 0 : R) else 0) = 0
    by_cases hn : n = 1 <;> simp [hn, CommRing.natCast_zero])
  natCast_succ k := DSeries.ext (fun n _ => by
    show (if n = 1 then (Nat.cast (k + 1) : R) else 0) =
      (if n = 1 then (Nat.cast k : R) else 0) + (if n = 1 then 1 else 0)
    by_cases hn : n = 1 <;> simp [hn, CommRing.natCast_succ, add_zero])
  pow_zero f := DSeries.ext (fun n _ => rfl)
  pow_succ f K := DSeries.ext (fun n _ => rfl)

private def dconst {R : Type u} [Zero R] (c : R) : DSeries R :=
  ⟨fun m => if m = 1 then c else 0, rfl⟩

private theorem dconst_mul {R : Type u} [CommRing R] (c : R) (s : DSeries R) {n : Nat} (hn : 1 ≤ n) :
    (dconst c * s).coeff n = c * s.coeff n := by
  change dconv (fun m => if m = 1 then c else 0) s.coeff n = c * s.coeff n
  rw [dconv_eq_div_sum _ _ hn]
  have h1 :
      sumRange (n + 1) (fun d =>
          if d = 0 then 0 else if n % d = 0 then (if d = 1 then c else 0) * s.coeff (n / d) else 0) =
        sumRange (n + 1) (fun d => if d = 1 then c * s.coeff n else 0) := by
    apply sumRange_congr; intro d _
    by_cases hd1 : d = 1
    · subst hd1; simp [Nat.mod_one, Nat.div_one]
    · by_cases hd0 : d = 0 <;> simp [hd0, hd1, zero_mul]
  rw [h1, sumRange_ite_eq]
  have hlt : 1 < n + 1 := by omega
  simp only [hlt, ite_true]

private theorem neg_one_pow_DSeries {R : Type u} [CommRing R] (k : Nat) :
    ((-1 : DSeries R) ^ k) = dconst ((-1 : R) ^ k) := by
  induction k with
  | zero =>
    apply DSeries.ext; intro m hm
    change deps m = (dconst ((-1 : R) ^ 0)).coeff m
    rw [CommRing.pow_zero]
    by_cases hm1 : m = 1 <;> simp [deps, dconst, hm1]
  | succ k ih =>
    apply DSeries.ext; intro m hm
    rw [CommRing.pow_succ, ih, CommRing.mul_comm]
    have hneg1 : (-1 : DSeries R) = dconst (-1 : R) := by
      apply DSeries.ext; intro t ht
      change -(deps t) = (if t = 1 then (-1 : R) else 0)
      by_cases ht1 : t = 1 <;> simp [deps, ht1, neg_zero]
    rw [hneg1, dconst_mul _ _ hm]
    by_cases hm1 : m = 1
    · subst hm1; simp [dconst, CommRing.pow_succ, CommRing.mul_comm]
    · simp [dconst, hm1, mul_zero]

private theorem sumRange_DSeries_coeff {R : Type u} [CommRing R]
    (m n : Nat) (F : Nat → DSeries R) :
    (sumRange m F).coeff n = sumRange m (fun i => (F i).coeff n) := by
  induction m with
  | zero => rfl
  | succ m ih =>
    rw [sumRange_succ, sumRange_succ]
    change (sumRange m F).coeff n + (F m).coeff n = _
    rw [ih]

/-- **Theorem 1.15 (`exp98` Multiplicative Dirichlet `K`-Step Heath-Brown Identity)**:
    For any `Lam, U, L, M, E` vanishing at `0` with `dconv Lam U n = L n` and
    `E n = dconv M U n - deps n` for all `n ≥ 1`, the exact `K`-step Dirichlet identity holds. -/
theorem dconv_heath_brown_identity (Lam U L M E : Nat → R)
    (hL0 : Lam 0 = 0) (hU0 : U 0 = 0) (hL0' : L 0 = 0) (hM0 : M 0 = 0) (hE0 : E 0 = 0)
    (hLam : ∀ n, 1 ≤ n → dconv Lam U n = L n)
    (hE : ∀ n, 1 ≤ n → E n = dconv M U n - deps n) (K : Nat) {n : Nat} (hn : 1 ≤ n) :
    Lam n =
      sumOneTo K (fun j =>
        (-1 : R) ^ (j - 1) * (binom K j : R) *
          dconv (dconv (dpow M j) (dpow U (j - 1))) L n) +
        (-1 : R) ^ K * dconv Lam (dpow E K) n := by
  let dLam : DSeries R := ⟨Lam, hL0⟩
  let dU : DSeries R := ⟨U, hU0⟩
  let dL : DSeries R := ⟨L, hL0'⟩
  let dM : DSeries R := ⟨M, hM0⟩
  let dE : DSeries R := ⟨E, hE0⟩
  have hA := hb_identity_commRing (A := DSeries R)
    (Lam := dLam) (U := dU) (L := dL) (M := dM) (E := dE)
    (DSeries.ext hLam) (DSeries.ext hE) K
  have hval := congrArg (fun s : DSeries R => s.coeff n) hA
  have hsum :
      (sumOneTo K (fun j =>
          (-1 : DSeries R) ^ (j - 1) * (binom K j : DSeries R) *
            dM ^ j * dU ^ (j - 1) * dL)).coeff n =
        sumOneTo K (fun j =>
          (-1 : R) ^ (j - 1) * (binom K j : R) *
            dconv (dconv (dpow M j) (dpow U (j - 1))) L n) := by
    unfold sumOneTo
    rw [sumRange_DSeries_coeff]
    apply sumRange_congr
    intro i _
    dsimp only
    have hnat : (Nat.cast (binom K (i + 1)) : DSeries R) = dconst (binom K (i + 1) : R) := rfl
    have hsc :
        ((-1 : DSeries R) ^ (i + 1 - 1) * (Nat.cast (binom K (i + 1)) : DSeries R)) =
          dconst ((-1 : R) ^ (i + 1 - 1) * (binom K (i + 1) : R)) := by
      rw [neg_one_pow_DSeries, hnat]
      apply DSeries.ext; intro m hm
      rw [dconst_mul _ _ hm]
      by_cases hm1 : m = 1
      · subst hm1; simp [dconst]
      · simp [dconst, hm1, mul_zero]
    have hreassoc :
        (-1 : DSeries R) ^ (i + 1 - 1) * (binom K (i + 1) : DSeries R) *
            dM ^ (i + 1) * dU ^ (i + 1 - 1) * dL =
          ((-1 : DSeries R) ^ (i + 1 - 1) * (binom K (i + 1) : DSeries R)) *
            ((dM ^ (i + 1) * dU ^ (i + 1 - 1)) * dL) := by
      calc
        ((((-1 : DSeries R) ^ (i + 1 - 1) * (binom K (i + 1) : DSeries R)) *
              dM ^ (i + 1)) * dU ^ (i + 1 - 1)) * dL
            = (((-1 : DSeries R) ^ (i + 1 - 1) * (binom K (i + 1) : DSeries R)) *
                (dM ^ (i + 1) * dU ^ (i + 1 - 1))) * dL := by
                rw [CommRing.mul_assoc _ (dM ^ (i + 1)) (dU ^ (i + 1 - 1))]
        _ = ((-1 : DSeries R) ^ (i + 1 - 1) * (binom K (i + 1) : DSeries R)) *
              ((dM ^ (i + 1) * dU ^ (i + 1 - 1)) * dL) :=
              CommRing.mul_assoc _ _ dL
    rw [hreassoc, hsc, dconst_mul _ _ hn]
    rfl
  have htail :
      ((-1 : DSeries R) ^ K * dLam * dE ^ K).coeff n =
        (-1 : R) ^ K * dconv Lam (dpow E K) n := by
    rw [CommRing.mul_assoc ((-1 : DSeries R) ^ K) dLam (dE ^ K),
      neg_one_pow_DSeries, dconst_mul _ _ hn]
    rfl
  have hadd_c : ∀ (x y : DSeries R), (x + y).coeff n = x.coeff n + y.coeff n := fun _ _ => rfl
  change Lam n = _ at hval
  rw [hadd_c, hsum, htail] at hval
  exact hval

/-- **Theorem 1.16 (`exp98` Flat-Top Plateau `E(d) = 0` Lemma for Multiplicative `Z` Grading)**:
    If `η(d) = 1` for `1 ≤ d ≤ z1` and `μ * 1 = ε` on `1 ≤ d ≤ z1`, then
    `E = M_η * 1 - ε` vanishes identically for `1 ≤ d ≤ z1`. -/
theorem dconv_plateau_E_vanishes (mu eta : Nat → R) (z1 : Nat)
    (heta : ∀ d, 1 ≤ d → d ≤ z1 → eta d = 1)
    (hmob : ∀ d, 1 ≤ d → d ≤ z1 → dconv mu (fun _ => 1) d = deps d) :
    ∀ d, 1 ≤ d → d ≤ z1 → dconv (fun k => mu k * eta k) (fun _ => 1) d - deps d = 0 := by
  intro d hd1 hdz
  have hconv : dconv (fun k => mu k * eta k) (fun _ => 1) d = dconv mu (fun _ => 1) d := by
    rw [dconv_eq_div_sum _ _ hd1, dconv_eq_div_sum _ _ hd1]
    apply sumRange_congr
    intro a ha
    by_cases ha0 : a = 0
    · simp [ha0]
    · by_cases hmod : d % a = 0
      · have ha1 : 1 ≤ a := by omega
        have haz : a ≤ z1 := by omega
        simp [ha0, hmod, heta a ha1 haz, mul_one]
      · simp [ha0, hmod]
  rw [hconv, hmob d hd1 hdz, sub_self]

/-- **Theorem 1.17 (`exp98` Multiplicative Plateau Vanishing `E^{*K}(n) = 0`)**:
    If `E(d) = 0` for all `1 ≤ d ≤ z1`, then `dpow E K n = 0` for all `1 ≤ n < (z1 + 1)^K`. -/
theorem dconv_dpow_eq_zero_of_plateau (E : Nat → R) (z1 : Nat)
    (hplat : ∀ d, 1 ≤ d → d ≤ z1 → E d = 0) :
    ∀ K n : Nat, 1 ≤ n → n < (z1 + 1) ^ K → dpow E K n = 0 := by
  intro K
  induction K with
  | zero =>
    intro n hn1 hlt
    rw [Nat.pow_zero] at hlt
    omega
  | succ K ih =>
    intro n hn1 hlt
    show dconv (dpow E K) E n = 0
    unfold dconv
    have hn0 : n ≠ 0 := by omega
    simp only [hn0, ite_false]
    apply sumRange_eq_zero_of_all_zero
    intro a _
    apply sumRange_eq_zero_of_all_zero
    intro b _
    by_cases hab : a * b = n
    · have ha1 : 1 ≤ a := by
        cases a with
        | zero => simp at hab; omega
        | succ _ => omega
      have hb1 : 1 ≤ b := by
        cases b with
        | zero => simp at hab; omega
        | succ _ => omega
      simp only [hab, ite_true]
      by_cases ha_lt : a < (z1 + 1) ^ K
      · rw [ih a ha1 ha_lt, zero_mul]
      · by_cases hb_le : b ≤ z1
        · rw [hplat b hb1 hb_le, mul_zero]
        · have hgeA : (z1 + 1) ^ K ≤ a := by omega
          have hgeB : z1 + 1 ≤ b := by omega
          have hmul : (z1 + 1) ^ (K + 1) ≤ a * b := by
            rw [Nat.pow_succ]
            exact Nat.mul_le_mul hgeA hgeB
          omega
    · simp only [hab, ite_false]

/-- **Theorem 1.18 (`exp98` `Z` Flat-Top `R_tail == 0` Theorem)**:
    If `E(d) = 0` for `1 ≤ d ≤ z1` and `N < (z1 + 1)^K` (e.g. `z1 = floor(N^{1/K})`),
    then `R_tail(n) = (-1)^K * (dconv Lam (dpow E K))(n) = 0` identically for ALL `1 ≤ n ≤ N`. -/
theorem dconv_Rtail_eq_zero_of_plateau (Lam E : Nat → R) (z1 K N : Nat)
    (hplat : ∀ d, 1 ≤ d → d ≤ z1 → E d = 0) (hN : N < (z1 + 1) ^ K) :
    ∀ n : Nat, 1 ≤ n → n ≤ N → (-1 : R) ^ K * dconv Lam (dpow E K) n = 0 := by
  intro n hn1 hnN
  have hconv : dconv Lam (dpow E K) n = 0 := by
    unfold dconv
    have hn0 : n ≠ 0 := by omega
    simp only [hn0, ite_false]
    apply sumRange_eq_zero_of_all_zero
    intro a _
    apply sumRange_eq_zero_of_all_zero
    intro b _
    by_cases hab : a * b = n
    · have hb1 : 1 ≤ b := by
        cases b with
        | zero => simp at hab; omega
        | succ _ => omega
      have ha1 : 1 ≤ a := by
        cases a with
        | zero => simp at hab; omega
        | succ _ => omega
      have hb_le : b ≤ n := by rw [← hab]; exact Nat.le_mul_of_pos_left b ha1
      have hb_lt : b < (z1 + 1) ^ K := by omega
      simp only [hab, ite_true]
      rw [dconv_dpow_eq_zero_of_plateau E z1 hplat K b hb1 hb_lt, mul_zero]
    · simp only [hab, ite_false]
  rw [hconv, mul_zero]

end DConvAlgebra


/-! ### Section 2: 8-Point Wick Diagonal/Off-Diagonal Identity & `CS_L4` Wiener-`L^1` Bound (`exp85`, `exp86`, `exp98`) -/

/-- Discrete bicharacter `ψ : G → G → A` on a finite abelian group `G` satisfying orthogonality. -/
structure Bicharacter (G : Type u) (A : Type v) [FinGroup G] [DecidableEq G] [CommRing A] where
  ψ : G → G → A
  ψ_zero_left : ∀ h : G, ψ 0 h = 1
  ψ_add_left : ∀ x y h : G, ψ (x + y) h = ψ x h * ψ y h
  ψ_ortho : ∀ x : G, sumFin (fun h : G => ψ x h) = if x = 0 then (FinIndex.card G : A) else 0

section WickAndParseval

variable {G : Type u} {A : Type v} [FinGroup G] [DecidableEq G] [CommRing A]

/-- **Theorem 2.1 (Parseval 2nd-Moment Identity on Any Finite Abelian Group)**:
    For `f(h) = ∑_{ξ ∈ G} c(ξ) ψ(ξ, h)`, `∑_h f(h)^2 = |G| * ∑_ξ c(ξ) c(-ξ)`. -/
theorem parseval_second_moment (B : Bicharacter G A) (c : G → A) :
    sumFin (fun h : G => (sumFin (fun ξ : G => c ξ * B.ψ ξ h)) ^ 2) =
      (FinIndex.card G : A) * sumFin (fun ξ : G => c ξ * c (-ξ)) := by
  have hexp :
      sumFin (fun h : G => (sumFin (fun ξ : G => c ξ * B.ψ ξ h)) ^ 2) =
        sumFin (fun x1 : G => sumFin (fun x2 : G =>
          c x1 * c x2 * sumFin (fun h : G => B.ψ (x1 + x2) h))) := by
    have h1 :
        sumFin (fun h : G => (sumFin (fun ξ : G => c ξ * B.ψ ξ h)) ^ 2) =
          sumFin (fun h : G => sumFin (fun x1 : G => sumFin (fun x2 : G =>
            c x1 * c x2 * B.ψ (x1 + x2) h))) := by
      apply sumFin_congr
      intro h
      rw [pow_two, sumFin_mul_sumFin]
      apply sumFin_congr; intro x1
      apply sumFin_congr; intro x2
      rw [B.ψ_add_left]
      ac_rfl
    rw [h1, sumFin_comm]
    apply sumFin_congr; intro x1
    rw [sumFin_comm]
    apply sumFin_congr; intro x2
    rw [sumFin_mul_left]
  rw [hexp, ← sumFin_mul_left]
  apply sumFin_congr
  intro x1
  have hinner :
      sumFin (fun x2 : G => c x1 * c x2 * sumFin (fun h : G => B.ψ (x1 + x2) h)) =
        sumFin (fun x2 : G => if x2 = -x1 then (FinIndex.card G : A) * (c x1 * c x2) else 0) := by
    apply sumFin_congr
    intro x2
    rw [B.ψ_ortho (x1 + x2)]
    by_cases hx : x2 = -x1
    · subst hx
      simp only [fg_add_right_neg, ite_true]
      ac_rfl
    · have hne : x1 + x2 ≠ 0 := fun h => hx (fg_neg_eq_of_add_eq_zero h).symm
      simp only [hne, hx, ite_false, mul_zero]
  rw [hinner, sumFin_ite_eq]

/-- Total discrete 4-cycle moment `∑_{x1 + x2 + x3 + x4 = 0} c(x1) c(x2) c(x3) c(x4)`. -/
def M4_4cyc (c : G → A) : A :=
  sumFin (fun x1 : G => sumFin (fun x2 : G => sumFin (fun x3 : G =>
    c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))))

/-- **Theorem 2.2 (`exp85` / `exp86` 8-Point Spatial-to-4-Cycle Identity)**:
    For `f(h) = ∑_{ξ ∈ G} c(ξ) ψ(ξ, h)`, `∑_h f(h)^4 = |G| * M4_4cyc(c)`.
    When `c(ξ) = â(ξ) b̂(ξ)` (a 2-point convolution), this certifies the exact 8-point to 4-cycle bridge. -/
theorem parseval_fourth_moment_4cycle (B : Bicharacter G A) (c : G → A) :
    sumFin (fun h : G => (sumFin (fun ξ : G => c ξ * B.ψ ξ h)) ^ 4) =
      (FinIndex.card G : A) * M4_4cyc c := by
  have hexp :
      sumFin (fun h : G => (sumFin (fun ξ : G => c ξ * B.ψ ξ h)) ^ 4) =
        sumFin (fun x1 : G => sumFin (fun x2 : G => sumFin (fun x3 : G => sumFin (fun x4 : G =>
          c x1 * c x2 * c x3 * c x4 * sumFin (fun h : G => B.ψ (x1 + x2 + x3 + x4) h))))) := by
    have h0 :
        sumFin (fun h : G => (sumFin (fun ξ : G => c ξ * B.ψ ξ h)) ^ 4) =
          sumFin (fun h : G => sumFin (fun x1 : G => sumFin (fun x2 : G =>
            sumFin (fun x3 : G => sumFin (fun x4 : G =>
              c x1 * c x2 * c x3 * c x4 * B.ψ (x1 + x2 + x3 + x4) h))))) := by
      apply sumFin_congr
      intro h
      rw [pow_four, sumFin_mul_sumFin]
      have hm1 :
          sumFin (fun x1 => sumFin (fun x2 => (c x1 * B.ψ x1 h) * (c x2 * B.ψ x2 h))) *
              sumFin (fun x3 => c x3 * B.ψ x3 h) =
            sumFin (fun x1 => sumFin (fun x2 => sumFin (fun x3 =>
              (c x1 * B.ψ x1 h) * (c x2 * B.ψ x2 h) * (c x3 * B.ψ x3 h)))) := by
        rw [← sumFin_mul_right]
        apply sumFin_congr; intro x1
        rw [← sumFin_mul_right]
        apply sumFin_congr; intro x2
        rw [← sumFin_mul_left]
      rw [hm1, ← sumFin_mul_right]
      apply sumFin_congr; intro x1
      rw [← sumFin_mul_right]
      apply sumFin_congr; intro x2
      rw [← sumFin_mul_right]
      apply sumFin_congr; intro x3
      rw [← sumFin_mul_left]
      apply sumFin_congr; intro x4
      rw [B.ψ_add_left, B.ψ_add_left, B.ψ_add_left]
      ac_rfl
    rw [h0, sumFin_comm]
    apply sumFin_congr; intro x1
    rw [sumFin_comm]
    apply sumFin_congr; intro x2
    rw [sumFin_comm]
    apply sumFin_congr; intro x3
    rw [sumFin_comm]
    apply sumFin_congr; intro x4
    rw [sumFin_mul_left]
  rw [hexp]
  unfold M4_4cyc
  rw [← sumFin_mul_left]
  apply sumFin_congr; intro x1
  rw [← sumFin_mul_left]
  apply sumFin_congr; intro x2
  rw [← sumFin_mul_left]
  apply sumFin_congr; intro x3
  have h4 :
      sumFin (fun x4 : G => c x1 * c x2 * c x3 * c x4 *
          sumFin (fun h : G => B.ψ (x1 + x2 + x3 + x4) h)) =
        sumFin (fun x4 : G => if x4 = -(x1 + x2 + x3) then
          (FinIndex.card G : A) * (c x1 * c x2 * c x3 * c x4) else 0) := by
    apply sumFin_congr; intro x4
    rw [B.ψ_ortho (x1 + x2 + x3 + x4)]
    by_cases hx : x4 = -(x1 + x2 + x3)
    · subst hx
      simp only [fg_add_right_neg, ite_true]
      ac_rfl
    · have hne : x1 + x2 + x3 + x4 ≠ 0 := fun h => hx (fg_neg_eq_of_add_eq_zero h).symm
      simp only [hne, hx, ite_false, mul_zero]
  rw [h4, sumFin_ite_eq]

/-- Corollary 2.2b: 8-point convolution specialization `c(ξ) = aHat(ξ) * bHat(ξ)`. -/
theorem eight_point_conv_to_4cycle (B : Bicharacter G A) (aHat bHat : G → A) :
    sumFin (fun h : G => (sumFin (fun ξ : G => (aHat ξ * bHat ξ) * B.ψ ξ h)) ^ 4) =
      (FinIndex.card G : A) * M4_4cyc (fun ξ => aHat ξ * bHat ξ) :=
  parseval_fourth_moment_4cycle B (fun ξ => aHat ξ * bHat ξ)

/-! #### 4-Cycle Wick / Off-Diagonal Inclusion-Exclusion (`exp85` / `exp86`) -/

def indB {A : Type v} [Zero A] [One A] (b : Bool) : A :=
  if b then 1 else 0

def isPaired4 (x1 x2 x3 : G) : Bool :=
  decide (x1 + x2 = 0) || decide (x1 + x3 = 0) || decide (x2 + x3 = 0)

def M4_Wick (c : G → A) : A :=
  sumFin (fun x1 : G => sumFin (fun x2 : G => sumFin (fun x3 : G =>
    if isPaired4 x1 x2 x3 then c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)) else 0)))

def M4_off (c : G → A) : A :=
  sumFin (fun x1 : G => sumFin (fun x2 : G => sumFin (fun x3 : G =>
    if !(isPaired4 x1 x2 x3) then c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)) else 0)))

def wickW (c : G → A) (x : G) : A := c x * c (-x)
def M2_4cyc (c : G → A) : A := sumFin (wickW c)
def U2_4_4cyc (c : G → A) : A := sumFin (fun x => (wickW c x) ^ 2)
def T2_sum_4cyc (c : G → A) : A := sumFin (fun x => if x + x = 0 then (wickW c x) ^ 2 else 0)

omit [DecidableEq G] in
theorem p14_iff_p23 (x1 x2 x3 : G) :
    x1 + (-(x1 + x2 + x3)) = 0 ↔ x2 + x3 = 0 := by
  constructor
  · intro h
    have heq : x1 + x2 + x3 = x1 := by
      have h1 := fg_neg_eq_of_add_eq_zero h
      have h2 := congrArg (-·) h1
      rw [fg_neg_neg, fg_neg_neg] at h2
      exact h2.symm
    have heq2 : x1 + (x2 + x3) = x1 + 0 := by
      rw [← FinGroup.add_assoc, heq, fg_add_zero]
    exact fg_add_left_cancel heq2
  · intro h
    have h1 : x1 + x2 + x3 = x1 := by
      rw [FinGroup.add_assoc, h, fg_add_zero]
    rw [h1, fg_add_right_neg]

/-- **Theorem 2.3 (`exp85` Exact 4-Cycle Wick + Off-Diagonal Split)**:
    `M4_4cyc c = M4_Wick c + M4_off c`. -/
theorem four_cycle_wick_off_split (c : G → A) :
    M4_4cyc c = M4_Wick c + M4_off c := by
  unfold M4_4cyc M4_Wick M4_off
  rw [← sumFin_add]; apply sumFin_congr; intro x1
  rw [← sumFin_add]; apply sumFin_congr; intro x2
  rw [← sumFin_add]; apply sumFin_congr; intro x3
  cases isPaired4 x1 x2 x3
  · simp [CommRing.zero_add]
  · simp [add_zero]

private theorem indB_or3 (a b c : Bool) :
    (indB (a || b || c) : A) =
      indB a + indB b + indB c - indB (a && b) - indB (a && c) - indB (b && c) +
        indB (a && b && c) := by
  cases a <;> cases b <;> cases c <;> simp [indB, sub_self, add_zero, CommRing.zero_add,
    sub_zero, add_sub_cancel]

private theorem ie_sum_p12 (c : G → A) :
    sumFin (fun x1 : G => sumFin (fun x2 : G => sumFin (fun x3 : G =>
      indB (decide (x1 + x2 = 0)) * (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))))) =
      (M2_4cyc c) ^ 2 := by
  unfold M2_4cyc wickW
  rw [pow_two, sumFin_mul_sumFin]
  apply sumFin_congr; intro x1
  have hx2 :
      sumFin (fun x2 : G => sumFin (fun x3 : G =>
          indB (decide (x1 + x2 = 0)) * (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3))))) =
        sumFin (fun x2 : G => if x2 = -x1 then
          sumFin (fun x3 : G => c x1 * c (-x1) * (c x3 * c (-x3))) else 0) := by
    apply sumFin_congr; intro x2
    by_cases h12 : x2 = -x1
    · subst h12
      rw [ite_eq_left rfl, fg_add_right_neg, decide_eq_true rfl]
      apply sumFin_congr; intro x3
      have hind1 : (indB true : A) = 1 := rfl
      rw [hind1, CommRing.one_mul, FinGroup.zero_add]
      ac_rfl
    · have hne : x1 + x2 ≠ 0 := fun h => h12 (fg_neg_eq_of_add_eq_zero h).symm
      rw [ite_eq_right h12, decide_eq_false hne]
      have hz : sumFin (fun x3 : G => (indB false : A) * (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))) =
          sumFin (fun _ : G => (0 : A)) := by
        apply sumFin_congr; intro x3
        have hind0 : (indB false : A) = 0 := rfl
        rw [hind0, zero_mul]
      rw [hz, sumFin_const, mul_zero]
  rw [hx2, sumFin_ite_eq]

private theorem ie_sum_p13 (c : G → A) :
    sumFin (fun x1 : G => sumFin (fun x2 : G => sumFin (fun x3 : G =>
      indB (decide (x1 + x3 = 0)) * (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))))) =
      (M2_4cyc c) ^ 2 := by
  unfold M2_4cyc wickW
  rw [pow_two, sumFin_mul_sumFin]
  apply sumFin_congr; intro x1
  rw [sumFin_comm]
  have hx3 :
      sumFin (fun x3 : G => sumFin (fun x2 : G =>
          indB (decide (x1 + x3 = 0)) * (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3))))) =
        sumFin (fun x3 : G => if x3 = -x1 then
          sumFin (fun x2 : G => c x1 * c (-x1) * (c x2 * c (-x2))) else 0) := by
    apply sumFin_congr; intro x3
    by_cases h13 : x3 = -x1
    · subst h13
      rw [ite_eq_left rfl, fg_add_right_neg, decide_eq_true rfl]
      apply sumFin_congr; intro x2
      have hind1 : (indB true : A) = 1 := rfl
      rw [hind1, CommRing.one_mul, FinGroup.add_assoc, FinGroup.add_comm x2 (-x1),
        ← FinGroup.add_assoc, fg_add_right_neg, FinGroup.zero_add]
      ac_rfl
    · have hne : x1 + x3 ≠ 0 := fun h => h13 (fg_neg_eq_of_add_eq_zero h).symm
      rw [ite_eq_right h13, decide_eq_false hne]
      have hz : sumFin (fun x2 : G => (indB false : A) * (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))) =
          sumFin (fun _ : G => (0 : A)) := by
        apply sumFin_congr; intro x2
        have hind0 : (indB false : A) = 0 := rfl
        rw [hind0, zero_mul]
      rw [hz, sumFin_const, mul_zero]
  rw [hx3, sumFin_ite_eq]

private theorem ie_sum_p23 (c : G → A) :
    sumFin (fun x1 : G => sumFin (fun x2 : G => sumFin (fun x3 : G =>
      indB (decide (x2 + x3 = 0)) * (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))))) =
      (M2_4cyc c) ^ 2 := by
  unfold M2_4cyc wickW
  rw [pow_two, sumFin_mul_sumFin]
  apply sumFin_congr; intro x1
  apply sumFin_congr; intro x2
  have hx3 :
      sumFin (fun x3 : G =>
          indB (decide (x2 + x3 = 0)) * (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))) =
        sumFin (fun x3 : G => if x3 = -x2 then (c x1 * c (-x1)) * (c x2 * c (-x2)) else 0) := by
    apply sumFin_congr; intro x3
    by_cases h23 : x3 = -x2
    · subst h23
      rw [ite_eq_left rfl, fg_add_right_neg, decide_eq_true rfl]
      have hind1 : (indB true : A) = 1 := rfl
      rw [hind1, CommRing.one_mul, FinGroup.add_assoc, fg_add_right_neg, fg_add_zero]
      ac_rfl
    · have hne : x2 + x3 ≠ 0 := fun h => h23 (fg_neg_eq_of_add_eq_zero h).symm
      rw [ite_eq_right h23, decide_eq_false hne]
      have hind0 : (indB false : A) = 0 := rfl
      rw [hind0, zero_mul]
  rw [hx3, sumFin_ite_eq]

private theorem ie_sum_p12_p13 (c : G → A) :
    sumFin (fun x1 : G => sumFin (fun x2 : G => sumFin (fun x3 : G =>
      indB (decide (x1 + x2 = 0) && decide (x1 + x3 = 0)) *
        (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))))) =
      U2_4_4cyc c := by
  unfold U2_4_4cyc wickW
  apply sumFin_congr; intro x1
  have hx2 :
      sumFin (fun x2 : G => sumFin (fun x3 : G =>
          indB (decide (x1 + x2 = 0) && decide (x1 + x3 = 0)) *
            (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3))))) =
        sumFin (fun x2 : G => if x2 = -x1 then
          sumFin (fun x3 : G => if x3 = -x1 then (c x1 * c (-x1)) ^ 2 else 0) else 0) := by
    apply sumFin_congr; intro x2
    by_cases h12 : x2 = -x1
    · subst h12
      rw [ite_eq_left rfl, fg_add_right_neg, decide_eq_true rfl]
      apply sumFin_congr; intro x3
      rw [Bool.true_and]
      by_cases h13 : x3 = -x1
      · subst h13
        rw [ite_eq_left rfl, fg_add_right_neg, decide_eq_true rfl]
        have hind1 : (indB true : A) = 1 := rfl
        rw [hind1, CommRing.one_mul, FinGroup.zero_add, fg_neg_neg, pow_two]
        ac_rfl
      · have hne : x1 + x3 ≠ 0 := fun h => h13 (fg_neg_eq_of_add_eq_zero h).symm
        rw [ite_eq_right h13, decide_eq_false hne]
        have hind0 : (indB false : A) = 0 := rfl
        rw [hind0, zero_mul]
    · have hne : x1 + x2 ≠ 0 := fun h => h12 (fg_neg_eq_of_add_eq_zero h).symm
      rw [ite_eq_right h12, decide_eq_false hne]
      have hz : sumFin (fun x3 : G => indB (false && decide (x1 + x3 = 0)) *
            (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))) =
          sumFin (fun _ : G => (0 : A)) := by
        apply sumFin_congr; intro x3
        have hind0 : (indB false : A) = 0 := rfl
        rw [Bool.false_and, hind0, zero_mul]
      rw [hz, sumFin_const, mul_zero]
  rw [hx2, sumFin_ite_eq, sumFin_ite_eq]

private theorem ie_sum_p12_p23 (c : G → A) :
    sumFin (fun x1 : G => sumFin (fun x2 : G => sumFin (fun x3 : G =>
      indB (decide (x1 + x2 = 0) && decide (x2 + x3 = 0)) *
        (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))))) =
      U2_4_4cyc c := by
  unfold U2_4_4cyc wickW
  apply sumFin_congr; intro x1
  have hx2 :
      sumFin (fun x2 : G => sumFin (fun x3 : G =>
          indB (decide (x1 + x2 = 0) && decide (x2 + x3 = 0)) *
            (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3))))) =
        sumFin (fun x2 : G => if x2 = -x1 then
          sumFin (fun x3 : G => if x3 = x1 then (c x1 * c (-x1)) ^ 2 else 0) else 0) := by
    apply sumFin_congr; intro x2
    by_cases h12 : x2 = -x1
    · subst h12
      rw [ite_eq_left rfl, fg_add_right_neg, decide_eq_true rfl]
      apply sumFin_congr; intro x3
      rw [Bool.true_and]
      by_cases h23 : x3 = x1
      · subst h23
        rw [ite_eq_left rfl, FinGroup.add_left_neg, decide_eq_true rfl]
        have hind1 : (indB true : A) = 1 := rfl
        rw [hind1, CommRing.one_mul, FinGroup.zero_add, pow_two]
        ac_rfl
      · have hne : -x1 + x3 ≠ 0 := by
          intro h
          have : x3 = -(-x1) := (fg_neg_eq_of_add_eq_zero h).symm
          rw [fg_neg_neg] at this
          exact h23 this
        rw [ite_eq_right h23, decide_eq_false hne]
        have hind0 : (indB false : A) = 0 := rfl
        rw [hind0, zero_mul]
    · have hne : x1 + x2 ≠ 0 := fun h => h12 (fg_neg_eq_of_add_eq_zero h).symm
      rw [ite_eq_right h12, decide_eq_false hne]
      have hz : sumFin (fun x3 : G => indB (false && decide (x2 + x3 = 0)) *
            (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))) =
          sumFin (fun _ : G => (0 : A)) := by
        apply sumFin_congr; intro x3
        have hind0 : (indB false : A) = 0 := rfl
        rw [Bool.false_and, hind0, zero_mul]
      rw [hz, sumFin_const, mul_zero]
  rw [hx2, sumFin_ite_eq, sumFin_ite_eq]

private theorem ie_sum_p13_p23 (c : G → A) :
    sumFin (fun x1 : G => sumFin (fun x2 : G => sumFin (fun x3 : G =>
      indB (decide (x1 + x3 = 0) && decide (x2 + x3 = 0)) *
        (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))))) =
      U2_4_4cyc c := by
  unfold U2_4_4cyc wickW
  apply sumFin_congr; intro x1
  rw [sumFin_comm]
  have hx3 :
      sumFin (fun x3 : G => sumFin (fun x2 : G =>
          indB (decide (x1 + x3 = 0) && decide (x2 + x3 = 0)) *
            (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3))))) =
        sumFin (fun x3 : G => if x3 = -x1 then
          sumFin (fun x2 : G => if x2 = x1 then (c x1 * c (-x1)) ^ 2 else 0) else 0) := by
    apply sumFin_congr; intro x3
    by_cases h13 : x3 = -x1
    · subst h13
      rw [ite_eq_left rfl, fg_add_right_neg, decide_eq_true rfl]
      apply sumFin_congr; intro x2
      rw [Bool.true_and]
      by_cases h23 : x2 = x1
      · subst h23
        rw [ite_eq_left rfl, fg_add_right_neg, decide_eq_true rfl]
        have hind1 : (indB true : A) = 1 := rfl
        rw [hind1, CommRing.one_mul, FinGroup.add_assoc, fg_add_right_neg, fg_add_zero, pow_two]
        ac_rfl
      · have hne : x2 + -x1 ≠ 0 := by
          intro h
          have : -x2 = -x1 := fg_neg_eq_of_add_eq_zero h
          have h2 := congrArg (-·) this
          rw [fg_neg_neg, fg_neg_neg] at h2
          exact h23 h2
        rw [ite_eq_right h23, decide_eq_false hne]
        have hind0 : (indB false : A) = 0 := rfl
        rw [hind0, zero_mul]
    · have hne : x1 + x3 ≠ 0 := fun h => h13 (fg_neg_eq_of_add_eq_zero h).symm
      rw [ite_eq_right h13, decide_eq_false hne]
      have hz : sumFin (fun x2 : G => indB (false && decide (x2 + x3 = 0)) *
            (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))) =
          sumFin (fun _ : G => (0 : A)) := by
        apply sumFin_congr; intro x2
        have hind0 : (indB false : A) = 0 := rfl
        rw [Bool.false_and, hind0, zero_mul]
      rw [hz, sumFin_const, mul_zero]
  rw [hx3, sumFin_ite_eq, sumFin_ite_eq]

private theorem ie_sum_triple (c : G → A) :
    sumFin (fun x1 : G => sumFin (fun x2 : G => sumFin (fun x3 : G =>
      indB (decide (x1 + x2 = 0) && decide (x1 + x3 = 0) && decide (x2 + x3 = 0)) *
        (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))))) =
      T2_sum_4cyc c := by
  unfold T2_sum_4cyc wickW
  apply sumFin_congr; intro x1
  have hx2 :
      sumFin (fun x2 : G => sumFin (fun x3 : G =>
          indB (decide (x1 + x2 = 0) && decide (x1 + x3 = 0) && decide (x2 + x3 = 0)) *
            (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3))))) =
        sumFin (fun x2 : G => if x2 = -x1 then
          sumFin (fun x3 : G => if x3 = -x1 then
            (if x1 + x1 = 0 then (c x1 * c (-x1)) ^ 2 else 0) else 0) else 0) := by
    apply sumFin_congr; intro x2
    by_cases h12 : x2 = -x1
    · subst h12
      rw [ite_eq_left rfl, fg_add_right_neg, decide_eq_true rfl]
      apply sumFin_congr; intro x3
      rw [Bool.true_and]
      by_cases h13 : x3 = -x1
      · subst h13
        rw [ite_eq_left rfl, fg_add_right_neg, decide_eq_true rfl, Bool.true_and]
        by_cases h2x : x1 + x1 = 0
        · have hneg2 : -x1 + -x1 = 0 := by rw [← fg_neg_add, h2x, fg_neg_zero]
          rw [ite_eq_left h2x, decide_eq_true hneg2]
          have hind1 : (indB true : A) = 1 := rfl
          rw [hind1, CommRing.one_mul, FinGroup.zero_add, fg_neg_neg, pow_two]
          ac_rfl
        · have hneg2 : -x1 + -x1 ≠ 0 := by
            intro h
            have h' := congrArg (-·) h
            rw [fg_neg_add, fg_neg_neg, fg_neg_zero] at h'
            exact h2x h'
          rw [ite_eq_right h2x, decide_eq_false hneg2]
          have hind0 : (indB false : A) = 0 := rfl
          rw [hind0, zero_mul]
      · have hne : x1 + x3 ≠ 0 := fun h => h13 (fg_neg_eq_of_add_eq_zero h).symm
        rw [ite_eq_right h13, decide_eq_false hne, Bool.false_and]
        have hind0 : (indB false : A) = 0 := rfl
        rw [hind0, zero_mul]
    · have hne : x1 + x2 ≠ 0 := fun h => h12 (fg_neg_eq_of_add_eq_zero h).symm
      rw [ite_eq_right h12, decide_eq_false hne]
      have hz : sumFin (fun x3 : G =>
            indB (false && decide (x1 + x3 = 0) && decide (x2 + x3 = 0)) *
              (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))) =
          sumFin (fun _ : G => (0 : A)) := by
        apply sumFin_congr; intro x3
        have hind0 : (indB false : A) = 0 := rfl
        rw [Bool.false_and, Bool.false_and, hind0, zero_mul]
      rw [hz, sumFin_const, mul_zero]
  rw [hx2, sumFin_ite_eq, sumFin_ite_eq]

/-- **Theorem 2.4 (`exp85` / `exp86` Three-Pairing Inclusion-Exclusion Identity)**:
    `M4_Wick c = 3 * (M2_4cyc c)^2 - 3 * (U2_4_4cyc c) + T2_sum_4cyc c`. -/
theorem wick_three_pairing_inclusion_exclusion (c : G → A) :
    M4_Wick c = (3 : A) * (M2_4cyc c) ^ 2 - (3 : A) * (U2_4_4cyc c) + T2_sum_4cyc c := by
  have hrew :
      M4_Wick c =
        sumFin (fun x1 : G => sumFin (fun x2 : G => sumFin (fun x3 : G =>
          indB (isPaired4 x1 x2 x3) * (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))))) := by
    unfold M4_Wick
    apply sumFin_congr; intro x1
    apply sumFin_congr; intro x2
    apply sumFin_congr; intro x3
    cases hpair : isPaired4 x1 x2 x3
    · simp [indB, zero_mul]
    · simp [indB, CommRing.one_mul]
  rw [hrew]
  have hexp :
      sumFin (fun x1 : G => sumFin (fun x2 : G => sumFin (fun x3 : G =>
          indB (isPaired4 x1 x2 x3) * (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))))) =
        (sumFin (fun x1 => sumFin (fun x2 => sumFin (fun x3 =>
            indB (decide (x1 + x2 = 0)) * (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))))) +
          sumFin (fun x1 => sumFin (fun x2 => sumFin (fun x3 =>
            indB (decide (x1 + x3 = 0)) * (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))))) +
          sumFin (fun x1 => sumFin (fun x2 => sumFin (fun x3 =>
            indB (decide (x2 + x3 = 0)) * (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3))))))) -
        (sumFin (fun x1 => sumFin (fun x2 => sumFin (fun x3 =>
            indB (decide (x1 + x2 = 0) && decide (x1 + x3 = 0)) *
              (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))))) +
          sumFin (fun x1 => sumFin (fun x2 => sumFin (fun x3 =>
            indB (decide (x1 + x2 = 0) && decide (x2 + x3 = 0)) *
              (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))))) +
          sumFin (fun x1 => sumFin (fun x2 => sumFin (fun x3 =>
            indB (decide (x1 + x3 = 0) && decide (x2 + x3 = 0)) *
              (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3))))))) +
        sumFin (fun x1 => sumFin (fun x2 => sumFin (fun x3 =>
          indB (decide (x1 + x2 = 0) && decide (x1 + x3 = 0) && decide (x2 + x3 = 0)) *
            (c x1 * c x2 * c x3 * c (-(x1 + x2 + x3)))))) := by
    have hsplit : ∀ (f1 f2 f3 g12 g13 g23 t123 : G → G → G → A),
        sumFin (fun x1 => sumFin (fun x2 => sumFin (fun x3 =>
          ((f1 x1 x2 x3 + f2 x1 x2 x3 + f3 x1 x2 x3) -
            g12 x1 x2 x3 - g13 x1 x2 x3 - g23 x1 x2 x3 + t123 x1 x2 x3)))) =
        (sumFin (fun x1 => sumFin (fun x2 => sumFin (f1 x1 x2))) +
          sumFin (fun x1 => sumFin (fun x2 => sumFin (f2 x1 x2))) +
          sumFin (fun x1 => sumFin (fun x2 => sumFin (f3 x1 x2)))) -
        (sumFin (fun x1 => sumFin (fun x2 => sumFin (g12 x1 x2))) +
          sumFin (fun x1 => sumFin (fun x2 => sumFin (g13 x1 x2))) +
          sumFin (fun x1 => sumFin (fun x2 => sumFin (g23 x1 x2)))) +
        sumFin (fun x1 => sumFin (fun x2 => sumFin (t123 x1 x2))) := by
      intro f1 f2 f3 g12 g13 g23 t123
      simp only [sumFin_add, sumFin_sub, sub_sub_eq_sub_add]
    rw [← hsplit]
    apply sumFin_congr; intro x1
    apply sumFin_congr; intro x2
    apply sumFin_congr; intro x3
    unfold isPaired4
    rw [indB_or3]
    simp only [right_distrib, sub_mul]
  rw [hexp, ie_sum_p12, ie_sum_p13, ie_sum_p23, ie_sum_p12_p13, ie_sum_p12_p23, ie_sum_p13_p23,
    ie_sum_triple, three_mul, three_mul]

/-- **Theorem 2.5 (`exp85` Odd-Order `F_3^n` Specialization)**:
    Whenever `G` has trivial 2-torsion (`∀ x : G, x + x = 0 → x = 0`, e.g. `F_3^n`),
    `T2_sum_4cyc c = (wickW c 0)^2`, so `M4_Wick c = 3 * M2^2 - 3 * U2_4 + (c 0 * c (-0))^2`. -/
theorem wick_odd_order_formula (c : G → A) (hodd : ∀ x : G, x + x = 0 → x = 0) :
    M4_Wick c = (3 : A) * (M2_4cyc c) ^ 2 - (3 : A) * (U2_4_4cyc c) + (wickW c 0) ^ 2 := by
  rw [wick_three_pairing_inclusion_exclusion]
  congr 1
  unfold T2_sum_4cyc
  have h0 :
      sumFin (fun x : G => if x + x = 0 then (wickW c x) ^ 2 else 0) =
        sumFin (fun x : G => if x = 0 then (wickW c x) ^ 2 else 0) := by
    apply sumFin_congr; intro x
    by_cases hx : x = 0
    · subst hx; simp [fg_add_zero]
    · have hne : x + x ≠ 0 := fun h => hx (hodd x h)
      simp [hx, hne]
  rw [h0, sumFin_ite_eq]

/-- **Theorem 2.6 (`exp85` / `exp86` Even Cyclic `Z / (2*(m+1)) Z` Formula)**:
    On `Fin (2 * (m + 1))`, the 2-torsion term equals `(w 0)^2 + (w (m+1))^2`,
    matching `M4_Wick^Z = 3 M2^2 - 3 U2_4 + |c(0)|^4 + |c(L/2)|^4`. -/
private theorem zmod_even_2tor_nat {m v k : Nat} (hv : v < 2 * (m + 1))
    (hk : v + v = (2 * (m + 1)) * k) : v = 0 ∨ v = m + 1 := by
  have hk_lt : k < 2 := by
    have hmul : (2 * (m + 1)) * k < (2 * (m + 1)) * 2 := by omega
    exact Nat.lt_of_mul_lt_mul_left hmul
  have hk_cases : k = 0 ∨ k = 1 := by omega
  rcases hk_cases with rfl | rfl
  · left; rw [Nat.mul_zero] at hk; omega
  · right
    have hk1 : v + v = 2 * m + 2 := by
      rw [Nat.mul_one, Nat.mul_add, Nat.mul_one] at hk
      exact hk
    omega

theorem wick_zmod_even_formula (m : Nat) (c : Fin (2 * (m + 1)) → A) :
    M4_Wick c = (3 : A) * (M2_4cyc c) ^ 2 - (3 : A) * (U2_4_4cyc c) +
      ((wickW c ⟨0, by omega⟩) ^ 2 + (wickW c ⟨m + 1, by omega⟩) ^ 2) := by
  rw [wick_three_pairing_inclusion_exclusion]
  congr 1
  have hsum :
      T2_sum_4cyc c =
        sumFin (fun x : Fin (2 * (m + 1)) =>
          (if x = ⟨0, by omega⟩ then (wickW c x) ^ 2 else 0) +
          (if x = ⟨m + 1, by omega⟩ then (wickW c x) ^ 2 else 0)) := by
    change sumFin (fun x : Fin (2 * (m + 1)) => if x + x = 0 then (wickW c x) ^ 2 else 0) = _
    let x0 : Fin (2 * (m + 1)) := ⟨0, by omega⟩
    let xh : Fin (2 * (m + 1)) := ⟨m + 1, by omega⟩
    have hne0h : xh ≠ x0 := by
      intro h
      have hv := congrArg Fin.val h
      change m + 1 = 0 at hv
      omega
    have h2tor : ∀ x : Fin (2 * (m + 1)), x + x = 0 ↔ x = x0 ∨ x = xh := by
      intro x
      constructor
      · intro hx
        have hv := congrArg Fin.val hx
        change (x.val + x.val) % (2 * (m + 1)) = 0 at hv
        have hdvd : (2 * (m + 1)) ∣ (x.val + x.val) := Nat.dvd_of_mod_eq_zero hv
        rcases hdvd with ⟨k, hk⟩
        rcases zmod_even_2tor_nat x.isLt hk with h0 | hh
        · exact Or.inl (Fin.ext h0)
        · exact Or.inr (Fin.ext hh)
      · rintro (rfl | rfl)
        · apply Fin.ext; change (0 + 0) % (2 * (m + 1)) = 0; simp [Nat.zero_mod]
        · apply Fin.ext
          change ((m + 1) + (m + 1)) % (2 * (m + 1)) = 0
          have hmul : (m + 1) + (m + 1) = 2 * (m + 1) := by
            rw [Nat.mul_add, Nat.mul_one]; omega
          rw [hmul, Nat.mod_self]
    apply sumFin_congr; intro x
    by_cases hx0 : x = x0
    · have hx0h : x ≠ xh := fun h => hne0h (h ▸ hx0)
      have h2x : x + x = 0 := (h2tor x).mpr (Or.inl hx0)
      rw [ite_eq_left h2x, ite_eq_left hx0, ite_eq_right hx0h, add_zero]
    · by_cases hxh : x = xh
      · have h2x : x + x = 0 := (h2tor x).mpr (Or.inr hxh)
        rw [ite_eq_left h2x, ite_eq_right hx0, ite_eq_left hxh, CommRing.zero_add]
      · have h2x : x + x ≠ 0 := fun h => by
          rcases (h2tor x).mp h with h1 | h2
          · exact hx0 h1
          · exact hxh h2
        rw [ite_eq_right h2x, ite_eq_right hx0, ite_eq_right hxh, add_zero]
  rw [hsum, sumFin_add, sumFin_ite_eq, sumFin_ite_eq]

/-- **Theorem 2.7 (`exp85` Conjugate-Symmetry Reality of Wick Moment)**:
    For `c : G → ComplexPair R` with `c(-x) = conj(c(x))`, `M4_Wick c` has zero imaginary part
    and real part `3 * M2^2 - 3 * U2_4 + ∑_{2x=0} (normSq (c x))^2`. -/
theorem wick_conj_symm_real {R : Type w} [CommRing R] (c : G → ComplexPair R)
    (hsym : ∀ x : G, c (-x) = ComplexPair.conj (c x)) :
    M4_Wick c = ComplexPair.ofReal (
      (3 : R) * (sumFin (fun x => ComplexPair.normSq (c x))) ^ 2 -
      (3 : R) * sumFin (fun x => (ComplexPair.normSq (c x)) ^ 2) +
      sumFin (fun x => if x + x = 0 then (ComplexPair.normSq (c x)) ^ 2 else 0)) := by
  rw [wick_three_pairing_inclusion_exclusion]
  have hw : ∀ x : G, wickW c x = ComplexPair.ofReal (ComplexPair.normSq (c x)) := by
    intro x
    unfold wickW
    rw [hsym x, ComplexPair.mul_conj_self]
  have hM2 : M2_4cyc c = ComplexPair.ofReal (sumFin (fun x => ComplexPair.normSq (c x))) := by
    unfold M2_4cyc
    rw [ComplexPair.ofReal_sumFin]
    exact sumFin_congr hw
  have hU2 : U2_4_4cyc c = ComplexPair.ofReal (sumFin (fun x => (ComplexPair.normSq (c x)) ^ 2)) := by
    unfold U2_4_4cyc
    rw [ComplexPair.ofReal_sumFin]
    apply sumFin_congr; intro x
    rw [hw x, ComplexPair.ofReal_pow]
  have hT2 : T2_sum_4cyc c =
      ComplexPair.ofReal (sumFin (fun x => if x + x = 0 then (ComplexPair.normSq (c x)) ^ 2 else 0)) := by
    unfold T2_sum_4cyc
    rw [ComplexPair.ofReal_sumFin]
    apply sumFin_congr; intro x
    by_cases h2 : x + x = 0
    · simp only [h2, ite_true]
      rw [hw x, ComplexPair.ofReal_pow]
    · simp [h2]; rfl
  rw [hM2, hU2, hT2]
  have h3 : (3 : ComplexPair R) = ComplexPair.ofReal (3 : R) := rfl
  rw [h3, ← ComplexPair.ofReal_pow, ← ComplexPair.ofReal_mul, ← ComplexPair.ofReal_mul,
    ← ComplexPair.ofReal_sub, ← ComplexPair.ofReal_add]

end WickAndParseval

section WienerAndCSL4

variable {R : Type v} [LinearOrderedCommRing R]

theorem sumFin_sq_le_sq_sumFin {G : Type u} [FinIndex G] (w : G → R) (hw : ∀ x, 0 ≤ w x) :
    sumFin (fun x => (w x) ^ 2) ≤ (sumFin w) ^ 2 := by
  have hnonneg : ∀ x : G, (w x) ^ 2 ≤ w x * sumFin w := by
    intro x
    rw [pow_two]
    exact mul_le_mul_of_nonneg_left (mem_le_sumFin w x hw) (hw x)
  have hsum := sumFin_le_sumFin _ _ hnonneg
  rwa [sumFin_mul_right, ← pow_two] at hsum

/-- **Theorem 2.8 (`exp85` Universal Wick Sandwich & Kurtosis `≤ 3` Bound)**:
    For any `FinGroup G` and `0 ≤ w x`:
    `0 ≤ 3 M2^2 - 3 U2_4 ≤ 3 M2^2 - 3 U2_4 + T2_sum ≤ 3 M2^2 - 2 U2_4 ≤ 3 M2^2`. -/
theorem wick_lower_and_upper_sandwich {G : Type u} [FinGroup G] [DecidableEq G] (w : G → R) (hw : ∀ x, 0 ≤ w x) :
    let M2 := sumFin w
    let U2_4 := sumFin (fun x => (w x) ^ 2)
    let T2 := sumFin (fun x => if x + x = 0 then (w x) ^ 2 else 0)
    0 ≤ (3 : R) * M2 ^ 2 - (3 : R) * U2_4 ∧
      (3 : R) * M2 ^ 2 - (3 : R) * U2_4 ≤ (3 : R) * M2 ^ 2 - (3 : R) * U2_4 + T2 ∧
      (3 : R) * M2 ^ 2 - (3 : R) * U2_4 + T2 ≤ (3 : R) * M2 ^ 2 - (2 : R) * U2_4 ∧
      (3 : R) * M2 ^ 2 - (2 : R) * U2_4 ≤ (3 : R) * M2 ^ 2 := by
  intro M2 U2_4 T2
  have hU_le : U2_4 ≤ M2 ^ 2 := sumFin_sq_le_sq_sumFin w hw
  have h0U : 0 ≤ U2_4 := sumFin_nonneg _ (fun x => sq_nonneg (w x))
  have h0T : 0 ≤ T2 := sumFin_nonneg _ (fun x => by
    by_cases h2 : x + x = 0
    · simp [h2, sq_nonneg]
    · simp [h2, LinearOrderedCommRing.le_refl])
  have hT_le : T2 ≤ U2_4 :=
    sumFin_filter_le (fun x => x + x = 0) (fun x => (w x) ^ 2) (fun x => sq_nonneg (w x))
  refine ⟨?_, ?_, ?_, ?_⟩
  · apply le_of_sub_nonneg
    rw [sub_zero, ← mul_sub]
    exact LinearOrderedCommRing.mul_nonneg (natCast_nonneg 3) (sub_nonneg_of_le hU_le)
  · exact le_add_of_nonneg_right h0T
  · have hsum : (3 : R) * M2 ^ 2 - (3 : R) * U2_4 + T2 ≤
        (3 : R) * M2 ^ 2 - (3 : R) * U2_4 + U2_4 :=
      LinearOrderedCommRing.add_le_add_left hT_le _
    have hid : (3 : R) * M2 ^ 2 - (3 : R) * U2_4 + U2_4 = (3 : R) * M2 ^ 2 - (2 : R) * U2_4 := by
      rw [three_mul U2_4, two_mul U2_4]
      simp only [CommRing.sub_eq_add_neg]
      repeat rw [neg_add]
      have hre : (3 : R) * M2 ^ 2 + (-(U2_4) + -(U2_4) + -(U2_4)) + U2_4 =
          ((3 : R) * M2 ^ 2 + (-(U2_4) + -(U2_4))) + (-(U2_4) + U2_4) := by ac_rfl
      rw [hre, CommRing.add_left_neg, add_zero]
    rwa [hid] at hsum
  · apply le_of_sub_nonneg
    have hdiff : (3 : R) * M2 ^ 2 - ((3 : R) * M2 ^ 2 - (2 : R) * U2_4) = (2 : R) * U2_4 := by
      simp only [CommRing.sub_eq_add_neg]
      rw [neg_add, neg_neg]
      have h : (3 : R) * M2 ^ 2 + (-((3 : R) * M2 ^ 2) + (2 : R) * U2_4) =
          ((3 : R) * M2 ^ 2 + -((3 : R) * M2 ^ 2)) + (2 : R) * U2_4 := by ac_rfl
      rw [h, add_right_neg, CommRing.zero_add]
    rw [hdiff]
    exact LinearOrderedCommRing.mul_nonneg (natCast_nonneg 2) h0U

/-- **Theorem 2.9 (`exp85` Wiener-`L^1` to `L^2` Cauchy–Schwarz Bound)**:
    `(∑_{ξ ∈ G} a ξ)^2 ≤ N_dom * ∑_{ξ ∈ G} (a ξ)^2`. -/
theorem wiener_L1_sq_le_card_mul_L2 {G : Type u} [FinIndex G] (a : G → R) :
    (sumFin a) ^ 2 ≤ (FinIndex.card G : R) * sumFin (fun ξ => (a ξ) ^ 2) :=
  cauchy_schwarz_sumFin_one a

/-- **Theorem 2.10 (`exp85` 4th-Power Wiener-`L^1` Bound)**:
    `(∑_{ξ ∈ G} a ξ)^4 ≤ N_dom^2 * (∑_{ξ ∈ G} (a ξ)^2)^2`. -/
theorem wiener_L1_fourth_le_card_sq_mul_L2_sq {G : Type u} [FinIndex G] (a : G → R) :
    (sumFin a) ^ 4 ≤ (FinIndex.card G : R) ^ 2 * (sumFin (fun ξ => (a ξ) ^ 2)) ^ 2 := by
  let S := sumFin a
  let Q := sumFin (fun ξ => (a ξ) ^ 2)
  let N : R := (FinIndex.card G : R)
  have hCS : S ^ 2 ≤ N * Q := cauchy_schwarz_sumFin_one a
  have hS2 : 0 ≤ S ^ 2 := sq_nonneg S
  have hNQ : 0 ≤ N * Q :=
    LinearOrderedCommRing.mul_nonneg (natCast_nonneg (FinIndex.card G))
      (sumFin_nonneg _ (fun ξ => sq_nonneg (a ξ)))
  have hsq : (S ^ 2) ^ 2 ≤ (N * Q) ^ 2 :=
    LinearOrderedCommRing.le_trans
      (mul_le_mul_of_nonneg_left hCS hS2 |> fun h => by rwa [← pow_two] at h)
      (mul_le_mul_of_nonneg_right hCS hNQ |> fun h => by rwa [← pow_two] at h)
  have h4 : S ^ 4 = (S ^ 2) ^ 2 := by
    rw [pow_four, pow_two S, pow_two (S * S), CommRing.mul_assoc]
  rw [← h4, mul_pow] at hsq
  exact hsq

/-- **Theorem 2.11 (`exp85` / `exp86` / `exp98` `CS_L4` Squared Wiener-`L^1` Closure Bound)**:
    For `F = r^2` with `M4 = ∑_γ |F̂(γ)|^2`, `(∑_γ |F̂(γ)|)^2 ≤ N_dom * M4 = (CS_L4)^2`. -/
theorem cs_L4_sq_bound {G : Type u} [FinIndex G] (b : G → R) (M4 : R)
    (hPars : sumFin (fun γ => (b γ) ^ 2) = M4) :
    (sumFin b) ^ 2 ≤ (FinIndex.card G : R) * M4 := by
  rw [← hPars]
  exact cauchy_schwarz_sumFin_one b

/-- **Theorem 2.12 (`exp85` Kurtosis Monotonicity `(N_dom^{1/2} √M4)^2 ≤ C * N_dom * M2^2`)**:
    Whenever `M4 ≤ C * M2^2`, `N_dom * M4 ≤ C * (N_dom * M2^2)`. -/
theorem cs_L4_kurtosis_monotonicity (N_dom M2 M4 C : R)
    (hN : 0 ≤ N_dom) (hkap : M4 ≤ C * M2 ^ 2) :
    N_dom * M4 ≤ C * N_dom * M2 ^ 2 := by
  have h := mul_le_mul_of_nonneg_left hkap hN
  rwa [← CommRing.mul_assoc, CommRing.mul_comm N_dom C] at h

/-- **Theorem 2.13 (`exp85` Strict `CS_L4 < 1` Closure)**:
    If `(f_hat_L1)^2 ≤ N_dom * M4` and `N_dom * M4 < 1` (strictly), with `0 ≤ f_hat_L1`,
    then `f_hat_L1 < 1` identically. -/
theorem cs_L4_lt_one_of_moment_bound (f_hat_L1 N_dom M4 : R)
    (hf : 0 ≤ f_hat_L1) (hCS : f_hat_L1 ^ 2 ≤ N_dom * M4)
    (hstrict : N_dom * M4 ≤ 1 ∧ ¬ (1 : R) ≤ N_dom * M4) :
    f_hat_L1 ≤ 1 ∧ ¬ (1 : R) ≤ f_hat_L1 := by
  have h01 : (0 : R) ≤ 1 := by
    have hsq := sq_nonneg (1 : R)
    rwa [pow_two, CommRing.one_mul] at hsq
  have hsq1 : f_hat_L1 ^ 2 ≤ (1 : R) ^ 2 ∧ ¬ (1 : R) ^ 2 ≤ f_hat_L1 ^ 2 := by
    have hone : (1 : R) ^ 2 = 1 := by rw [pow_two, CommRing.one_mul]
    rw [hone]
    refine ⟨LinearOrderedCommRing.le_trans hCS hstrict.1, ?_⟩
    intro hle
    exact hstrict.2 (LinearOrderedCommRing.le_trans hle hCS)
  exact strict_lt_of_sq_lt hf h01 hsq1

end WienerAndCSL4

private theorem rat_nat_ne_zero (n : Nat) (hn : 1 ≤ n) : (n : Rat) ≠ 0 := by
  intro h
  have hv := congrArg Rat.num h
  change (n : Int) = 0 at hv
  omega

private theorem rat_nat_pos (n : Nat) (hn : 1 ≤ n) : (0 : Rat) < (n : Rat) :=
  Rat.natCast_pos.mpr (by omega)

private theorem rat_mul_right_cancel {c x y : Rat} (hc : c ≠ 0) (h : x * c = y * c) : x = y := by
  calc
    x = x * 1 := (mul_one x).symm
    _ = x * (c * c⁻¹) := by rw [Rat.mul_inv_cancel c hc]
    _ = (x * c) * c⁻¹ := by rw [← CommRing.mul_assoc]
    _ = (y * c) * c⁻¹ := by rw [h]
    _ = y * (c * c⁻¹) := CommRing.mul_assoc y c c⁻¹
    _ = y * 1 := by rw [Rat.mul_inv_cancel c hc]
    _ = y := mul_one y

private theorem rat_mul_left_cancel {c x y : Rat} (hc : c ≠ 0) (h : c * x = c * y) : x = y := by
  rw [CommRing.mul_comm c x, CommRing.mul_comm c y] at h
  exact rat_mul_right_cancel hc h

private theorem rat_div_cancel_mul (a b : Rat) (hb : b ≠ 0) : (a / b) * b = a := by
  rw [Rat.div_def, CommRing.mul_assoc, Rat.inv_mul_cancel b hb, mul_one]

private theorem rat_div_mul_cancel_left (b a : Rat) (hb : b ≠ 0) : b * (a / b) = a := by
  rw [CommRing.mul_comm b (a / b), rat_div_cancel_mul a b hb]

private theorem rat_div_of_mul_eq {a b c : Rat} (hb : b ≠ 0) (h : a = c * b) : a / b = c := by
  rw [h, Rat.div_def, CommRing.mul_assoc, Rat.mul_inv_cancel b hb, mul_one]

private theorem rat_cast_add (a b c : Nat) (h : a + b = c) :
    (Nat.cast a : Rat) + (Nat.cast b : Rat) = (Nat.cast c : Rat) := by
  rw [← natCast_add, h]

private theorem rat_cast_mul (a b c : Nat) (h : a * b = c) :
    (Nat.cast a : Rat) * (Nat.cast b : Rat) = (Nat.cast c : Rat) := by
  rw [← natCast_mul, h]

private theorem rat_sub_pos {a b : Rat} : 0 < b - a ↔ a < b := by
  have h := (Rat.add_lt_add_right (a := a) (b := b) (c := -a))
  rw [add_right_neg, ← CommRing.sub_eq_add_neg] at h
  exact h

private theorem rat_neg_lt_zero_of_pos {a : Rat} (ha : 0 < a) : -a < 0 := by
  have h := (Rat.add_lt_add_right (a := 0) (b := a) (c := -a)).mpr ha
  rwa [CommRing.zero_add, add_right_neg] at h

private theorem rat_neg_pos_of_lt_zero {a : Rat} (ha : a < 0) : 0 < -a := by
  have h := (Rat.add_lt_add_right (a := a) (b := 0) (c := -a)).mpr ha
  rwa [add_right_neg, CommRing.zero_add] at h

private theorem rat_mul_neg_of_neg_of_pos {a b : Rat} (ha : a < 0) (hb : 0 < b) : a * b < 0 := by
  have hpos : 0 < (-a) * b := Rat.mul_pos (rat_neg_pos_of_lt_zero ha) hb
  rw [neg_mul] at hpos
  have h := (Rat.add_lt_add_right (a := 0) (b := -(a * b)) (c := a * b)).mpr hpos
  have h0 : (0 : Rat) + a * b = a * b := CommRing.zero_add (a * b)
  have h1 : -(a * b) + a * b = 0 := CommRing.add_left_neg (a * b)
  rw [h0, h1] at h
  exact h

private theorem rat_mul_pos_of_neg_of_neg {a b : Rat} (ha : a < 0) (hb : b < 0) : 0 < a * b := by
  have hpos := Rat.mul_pos (rat_neg_pos_of_lt_zero ha) (rat_neg_pos_of_lt_zero hb)
  rwa [neg_mul_neg] at hpos

private theorem rat_inv_pos {a : Rat} (ha : 0 < a) : 0 < a⁻¹ := by
  have ha0 : a ≠ 0 := by
    intro hz
    rw [hz] at ha
    exact (Rat.not_le.mpr ha) (LinearOrderedCommRing.le_refl 0)
  by_cases hpos : 0 < a⁻¹
  · exact hpos
  · have hle : a⁻¹ ≤ 0 := Rat.not_lt.mp hpos
    have hneg : 0 ≤ -a⁻¹ := neg_nonneg_of_nonpos hle
    have hmul : 0 ≤ a * (-a⁻¹) := LinearOrderedCommRing.mul_nonneg (Rat.le_of_lt ha) hneg
    rw [mul_neg, Rat.mul_inv_cancel a ha0] at hmul
    have h01 : (1 : Rat) ≤ 0 := by
      have h := add_le_add_right hmul (1 : Rat)
      rwa [CommRing.zero_add, CommRing.add_left_neg] at h
    exact False.elim ((Rat.not_le.mpr (rat_nat_pos 1 (by omega))) h01)

private theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact Rat.mul_pos ha (rat_inv_pos hb)

/-- **Theorem 2.14 (`exp85` / `exp98` Exact Rational Step-6 `CS_L4` Ledger Thresholds)**:
    Verifies the exact rational threshold `delta = 2 * a2 - ak - 1`, `cs_exp = -(1/2) * delta`,
    and `cs_exp < 0 ↔ 2 * a2 - ak > 1`, plus all canonical `exp85`/`exp98` rows (`F3`, `Z`, `GM`, `WickBreaker`). -/
theorem step6_cs_exp_neg_iff (a2 ak : Rat) :
    (-((1 : Rat) / 2)) * (2 * a2 - ak - 1) < 0 ↔ 1 < 2 * a2 - ak := by
  have hhalf_pos : (0 : Rat) < (1 : Rat) / 2 :=
    rat_div_pos (rat_nat_pos 1 (by omega)) (rat_nat_pos 2 (by omega))
  have hneg_half : -((1 : Rat) / 2) < 0 := rat_neg_lt_zero_of_pos hhalf_pos
  constructor
  · intro h
    have hneg2 : (-2 : Rat) < 0 := rat_neg_lt_zero_of_pos (rat_nat_pos 2 (by omega))
    have h2 : (-2 : Rat) * ((-((1 : Rat) / 2)) * (2 * a2 - ak - 1)) > 0 :=
      rat_mul_pos_of_neg_of_neg hneg2 h
    have heq : (-2 : Rat) * ((-((1 : Rat) / 2)) * (2 * a2 - ak - 1)) = 2 * a2 - ak - 1 := by
      rw [← CommRing.mul_assoc]
      have h1 : (-2 : Rat) * (-((1 : Rat) / 2)) = 1 := by
        rw [neg_mul_neg]
        have h21 : (2 : Rat) * ((1 : Rat) / 2) = ((1 : Rat) / 2) * 2 := CommRing.mul_comm _ _
        rw [h21, rat_div_cancel_mul 1 2 (rat_nat_ne_zero 2 (by omega))]
      rw [h1, CommRing.one_mul]
    rw [heq] at h2
    exact rat_sub_pos.mp h2
  · intro h
    exact rat_mul_neg_of_neg_of_pos hneg_half (rat_sub_pos.mpr h)

theorem step6_exp85_exp98_ledger_rows :
    (1 - (2 : Rat) / ((12 : Rat) / 5) = 1 / 6) ∧
    (1 - (2 : Rat) / ((30 : Rat) / 13) = 2 / 15) ∧
    ((-((1 : Rat) / 2)) * (2 * (5 / 7) - 0 - 1) = -(3 / 14)) ∧
    ((-((1 : Rat) / 2)) * (2 * (7 / 10) - 0 - 1) = -(1 / 5)) ∧
    ((-((1 : Rat) / 2)) * (2 * (1 : Rat) - (3 / 2) - 1) = 1 / 4) ∧
    (0 < (2 * ((5 : Rat) / 7) - 0 - 1)) ∧
    (0 < (2 * ((7 : Rat) / 10) - 0 - 1)) ∧
    ((2 * (1 : Rat) - (3 / 2) - 1) < 0) := by
  have hn2 : (2 : Rat) ≠ 0 := rat_nat_ne_zero 2 (by omega)
  have hn4 : (4 : Rat) ≠ 0 := rat_nat_ne_zero 4 (by omega)
  have hn5 : (5 : Rat) ≠ 0 := rat_nat_ne_zero 5 (by omega)
  have hn6 : (6 : Rat) ≠ 0 := rat_nat_ne_zero 6 (by omega)
  have hn7 : (7 : Rat) ≠ 0 := rat_nat_ne_zero 7 (by omega)
  have hn10 : (10 : Rat) ≠ 0 := rat_nat_ne_zero 10 (by omega)
  have hn12 : (12 : Rat) ≠ 0 := rat_nat_ne_zero 12 (by omega)
  have hn13 : (13 : Rat) ≠ 0 := rat_nat_ne_zero 13 (by omega)
  have hn14 : (14 : Rat) ≠ 0 := rat_nat_ne_zero 14 (by omega)
  have hn15 : (15 : Rat) ≠ 0 := rat_nat_ne_zero 15 (by omega)
  have hn30 : (30 : Rat) ≠ 0 := rat_nat_ne_zero 30 (by omega)
  have h125 : ((12 : Rat) / 5) ≠ 0 := by
    intro h
    have hm := congrArg (· * (5 : Rat)) h
    rw [rat_div_cancel_mul 12 5 hn5, zero_mul] at hm
    exact hn12 hm
  have h3013 : ((30 : Rat) / 13) ≠ 0 := by
    intro h
    have hm := congrArg (· * (13 : Rat)) h
    rw [rat_div_cancel_mul 30 13 hn13, zero_mul] at hm
    exact hn30 hm
  have h2_125 : (2 : Rat) / ((12 : Rat) / 5) = 5 / 6 := by
    apply rat_div_of_mul_eq h125
    apply rat_mul_left_cancel hn6
    apply rat_mul_left_cancel hn5
    have hL : (5 : Rat) * ((6 : Rat) * ((5 / 6 : Rat) * ((12 : Rat) / 5))) = (5 : Rat) * (12 : Rat) := by
      have h1 : (6 : Rat) * ((5 / 6 : Rat) * ((12 : Rat) / 5)) =
          ((6 : Rat) * (5 / 6 : Rat)) * ((12 : Rat) / 5) := by rw [← CommRing.mul_assoc]
      rw [h1, rat_div_mul_cancel_left 6 5 hn6, rat_div_mul_cancel_left 5 12 hn5]
    have hR : (5 : Rat) * ((6 : Rat) * (2 : Rat)) = (5 : Rat) * (12 : Rat) := by
      rw [show (6 : Rat) * 2 = 12 from rat_cast_mul 6 2 12 rfl]
    rw [hR, ← hL]
  have hr1 : 1 - (2 : Rat) / ((12 : Rat) / 5) = 1 / 6 := by
    rw [h2_125]
    apply rat_mul_right_cancel hn6
    rw [sub_mul, CommRing.one_mul, rat_div_cancel_mul 5 6 hn6, rat_div_cancel_mul 1 6 hn6]
    apply add_left_cancel (a := (5 : Rat))
    rw [CommRing.add_comm (5 : Rat) ((6 : Rat) - 5), sub_add_cancel]
    exact (rat_cast_add 5 1 6 rfl).symm
  have h2_3013 : (2 : Rat) / ((30 : Rat) / 13) = 13 / 15 := by
    apply rat_div_of_mul_eq h3013
    apply rat_mul_left_cancel hn15
    apply rat_mul_left_cancel hn13
    have hL : (13 : Rat) * ((15 : Rat) * ((13 / 15 : Rat) * ((30 : Rat) / 13))) = (13 : Rat) * (30 : Rat) := by
      have h1 : (15 : Rat) * ((13 / 15 : Rat) * ((30 : Rat) / 13)) =
          ((15 : Rat) * (13 / 15 : Rat)) * ((30 : Rat) / 13) := by rw [← CommRing.mul_assoc]
      rw [h1, rat_div_mul_cancel_left 15 13 hn15, rat_div_mul_cancel_left 13 30 hn13]
    have hR : (13 : Rat) * ((15 : Rat) * (2 : Rat)) = (13 : Rat) * (30 : Rat) := by
      rw [show (15 : Rat) * 2 = 30 from rat_cast_mul 15 2 30 rfl]
    rw [hR, ← hL]
  have hr2 : 1 - (2 : Rat) / ((30 : Rat) / 13) = 2 / 15 := by
    rw [h2_3013]
    apply rat_mul_right_cancel hn15
    rw [sub_mul, CommRing.one_mul, rat_div_cancel_mul 13 15 hn15, rat_div_cancel_mul 2 15 hn15]
    apply add_left_cancel (a := (13 : Rat))
    rw [CommRing.add_comm (13 : Rat) ((15 : Rat) - 13), sub_add_cancel]
    exact (rat_cast_add 13 2 15 rfl).symm
  have hr3_inner : 2 * ((5 : Rat) / 7) - 0 - 1 = 3 / 7 := by
    apply rat_mul_right_cancel hn7
    rw [sub_zero, sub_mul, CommRing.one_mul, CommRing.mul_assoc,
      rat_div_cancel_mul 5 7 hn7, rat_div_cancel_mul 3 7 hn7]
    apply add_left_cancel (a := (7 : Rat))
    rw [CommRing.add_comm (7 : Rat) (2 * (5 : Rat) - 7), sub_add_cancel,
      show (2 : Rat) * 5 = 10 from rat_cast_mul 2 5 10 rfl]
    exact (rat_cast_add 7 3 10 rfl).symm
  have hr4_inner : 2 * ((7 : Rat) / 10) - 0 - 1 = 2 / 5 := by
    apply rat_mul_right_cancel hn10
    rw [sub_zero, sub_mul, CommRing.one_mul, CommRing.mul_assoc,
      rat_div_cancel_mul 7 10 hn10]
    have h10 : (10 : Rat) = 5 * 2 := (rat_cast_mul 5 2 10 rfl).symm
    have hR : (2 / 5 : Rat) * 10 = (2 / 5 : Rat) * 5 * 2 := by
      rw [h10, ← CommRing.mul_assoc]
    rw [hR, rat_div_cancel_mul 2 5 hn5]
    apply add_left_cancel (a := (10 : Rat))
    rw [CommRing.add_comm (10 : Rat) (2 * (7 : Rat) - 10), sub_add_cancel,
      show (2 : Rat) * 7 = 14 from rat_cast_mul 2 7 14 rfl,
      show (2 : Rat) * 2 = 4 from rat_cast_mul 2 2 4 rfl]
    exact (rat_cast_add 10 4 14 rfl).symm
  have hr5_inner : 2 * (1 : Rat) - (3 / 2) - 1 = -(1 / 2) := by
    apply rat_mul_right_cancel hn2
    rw [sub_mul, sub_mul, mul_one, CommRing.one_mul, rat_div_cancel_mul 3 2 hn2,
      neg_mul, rat_div_cancel_mul 1 2 hn2]
    apply add_left_cancel (a := (3 : Rat) + 2)
    rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg]
    have hre : (3 : Rat) + 2 + ((2 : Rat) * 2 + -(3) + -(2)) = 2 * 2 + ((-(3) + 3) + (-(2) + 2)) := by ac_rfl
    rw [hre, CommRing.add_left_neg, CommRing.add_left_neg, add_zero, add_zero]
    have hR : (3 : Rat) + 2 + -(1 : Rat) = (4 : Rat) := by
      have h32 : (3 : Rat) + 2 = 4 + 1 :=
        (rat_cast_add 3 2 5 rfl).trans (rat_cast_add 4 1 5 rfl).symm
      rw [h32, CommRing.add_assoc, add_right_neg, add_zero]
    rw [hR, show (2 : Rat) * 2 = 4 from rat_cast_mul 2 2 4 rfl]
  have hr3 : (-((1 : Rat) / 2)) * (2 * (5 / 7) - 0 - 1) = -(3 / 14) := by
    rw [hr3_inner, neg_mul]
    congr 1
    apply rat_mul_right_cancel hn14
    rw [rat_div_cancel_mul 3 14 hn14]
    have h14 : (14 : Rat) = 2 * 7 := (rat_cast_mul 2 7 14 rfl).symm
    have hL : ((1 : Rat) / 2) * (3 / 7) * (2 * 7) = (((1 : Rat) / 2) * 2) * ((3 / 7) * 7) := by
      ac_rfl
    rw [h14, hL, rat_div_cancel_mul 1 2 hn2, rat_div_cancel_mul 3 7 hn7, CommRing.one_mul]
  have hr4 : (-((1 : Rat) / 2)) * (2 * (7 / 10) - 0 - 1) = -(1 / 5) := by
    rw [hr4_inner, neg_mul]
    congr 1
    apply rat_mul_right_cancel hn5
    rw [rat_div_cancel_mul 1 5 hn5]
    have h2 : ((1 : Rat) / 2) * (2 / 5) * 5 = ((1 : Rat) / 2) * ((2 / 5) * 5) := CommRing.mul_assoc _ _ _
    rw [h2, rat_div_cancel_mul 2 5 hn5, rat_div_cancel_mul 1 2 hn2]
  have hr5 : (-((1 : Rat) / 2)) * (2 * (1 : Rat) - (3 / 2) - 1) = 1 / 4 := by
    rw [hr5_inner, neg_mul_neg]
    apply rat_mul_right_cancel hn4
    rw [rat_div_cancel_mul 1 4 hn4]
    have h4 : (4 : Rat) = 2 * 2 := (rat_cast_mul 2 2 4 rfl).symm
    have hL : ((1 : Rat) / 2) * ((1 : Rat) / 2) * (2 * 2) =
        (((1 : Rat) / 2) * 2) * (((1 : Rat) / 2) * 2) := by ac_rfl
    rw [h4, hL, rat_div_cancel_mul 1 2 hn2, CommRing.one_mul]
  have hr6 : 0 < 2 * ((5 : Rat) / 7) - 0 - 1 := by
    rw [hr3_inner]
    exact rat_div_pos (rat_nat_pos 3 (by omega)) (rat_nat_pos 7 (by omega))
  have hr7 : 0 < 2 * ((7 : Rat) / 10) - 0 - 1 := by
    rw [hr4_inner]
    exact rat_div_pos (rat_nat_pos 2 (by omega)) (rat_nat_pos 5 (by omega))
  have hr8 : 2 * (1 : Rat) - (3 / 2) - 1 < 0 := by
    rw [hr5_inner]
    exact rat_neg_lt_zero_of_pos (rat_div_pos (rat_nat_pos 1 (by omega)) (rat_nat_pos 2 (by omega)))
  exact ⟨hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8⟩


/-! ### Section 3: `D_{B2}` Non-Collision Welch-Floor & Dual-`v` CRT Orthogonal Decomposition (`exp58`, `exp96`) -/

section SidonAndWelch

/-- `B_2` Sidon uniqueness condition: `x_i + x_j = x_k + x_l → {i, j} = {k, l}`. -/
def IsSidonB2 {M : Nat} {G : Type u} [Add G] (x : Fin M → G) : Prop :=
  ∀ i j k l : Fin M, x i + x j = x k + x l → (i = k ∧ j = l) ∨ (i = l ∧ j = k)

/-- **Theorem 3.1 (`B_2` Sidon Implies Injectivity)**:
    Any `B_2` Sidon sequence `x : Fin M → G` in an abelian group is injective (`x i = x j → i = j`). -/
theorem sidon_injective {M : Nat} {G : Type u} [FinGroup G] {x : Fin M → G}
    (hx : IsSidonB2 x) {i j : Fin M} (hij : x i = x j) : i = j := by
  have hsum : x i + x i = x j + x i := by rw [hij]
  rcases hx i i j i hsum with ⟨h1, _⟩ | ⟨_, h2⟩
  · exact h1
  · exact h2

/-- **Theorem 3.2 (`B_2` Exact Solution Classification)**:
    In an abelian group, `x i + x j = x k + x l ↔ (k = i ∧ l = j) ∨ (k = j ∧ l = i)`. -/
theorem sidon_eq_iff {M : Nat} {G : Type u} [FinGroup G] {x : Fin M → G}
    (hx : IsSidonB2 x) (i j k l : Fin M) :
    x i + x j = x k + x l ↔ (k = i ∧ l = j) ∨ (k = j ∧ l = i) := by
  constructor
  · intro h
    rcases hx i j k l h with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · exact Or.inl ⟨h1.symm, h2.symm⟩
    · exact Or.inr ⟨h2.symm, h1.symm⟩
  · rintro (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩)
    · rfl
    · exact FinGroup.add_comm _ _

/-- Additive 4-tuple energy `E_2(x) = #{(i,j,k,l) ∈ (Fin M)^4 : x_i + x_j = x_k + x_l}`. -/
def additiveEnergy {M : Nat} {G : Type u} [DecidableEq G] [Add G] (x : Fin M → G) : Nat :=
  sumFin (fun i : Fin M => sumFin (fun j : Fin M =>
    sumFin (fun k : Fin M => sumFin (fun l : Fin M =>
      if x i + x j = x k + x l then 1 else 0))))

private theorem sumListNat_comm {α : Type u} {β : Type v}
    (xs : List α) (ys : List β) (f : α → β → Nat) :
    sumList xs (fun x => sumList ys (fun y => f x y)) =
      sumList ys (fun y => sumList xs (fun x => f x y)) := by
  induction xs with
  | nil =>
    simp only [sumList_nil]
    have h0 : sumList ys (fun _ => 0) = 0 := by
      rw [sumListNat_const, Nat.mul_zero]
    exact h0.symm
  | cons a as ih =>
    simp only [sumList_cons, ih]
    symm
    exact sumListNat_add ys (fun y => f a y) (fun y => sumList as (fun x => f x y))

private theorem sumFinNat_comm {α : Type u} {β : Type v} [FinIndex α] [FinIndex β]
    (f : α → β → Nat) :
    sumFin (fun x => sumFin (fun y => f x y)) =
      sumFin (fun y => sumFin (fun x => f x y)) := by
  unfold sumFin
  exact sumListNat_comm FinIndex.elems FinIndex.elems f

private theorem sumFinNat_const {α : Type u} [FinIndex α] (c : Nat) :
    sumFin (fun _ : α => c) = FinIndex.card α * c := by
  unfold sumFin FinIndex.card
  exact sumListNat_const FinIndex.elems c

/-- **Theorem 3.3 (`exp58` `D_{B2}` Non-Collision Exact Energy `E_2 = 2 * M^2 - M`)**:
    For ANY `B_2` Sidon map `x : Fin M → G`, there is zero off-diagonal excess:
    `additiveEnergy x + M = 2 * M^2` and `additiveEnergy x = 2 * M^2 - M`. -/
theorem sidon_additive_energy_add_eq {M : Nat} {G : Type u} [FinGroup G] [DecidableEq G]
    (x : Fin M → G) (hx : IsSidonB2 x) :
    additiveEnergy x + M = 2 * M ^ 2 := by
  have hinner : ∀ i j : Fin M,
      sumFin (fun k : Fin M => sumFin (fun l : Fin M =>
        if x i + x j = x k + x l then 1 else 0)) + (if i = j then 1 else 0) = 2 := by
    intro i j
    by_cases hij : i = j
    · subst hij
      simp only [ite_true]
      have h1 :
          sumFin (fun k : Fin M => sumFin (fun l : Fin M =>
              if x i + x i = x k + x l then 1 else 0)) =
            sumFin (fun k : Fin M => if k = i then
              sumFin (fun l : Fin M => if l = i then 1 else 0) else 0) := by
        unfold sumFin
        apply sumListNat_congr; intro k _
        by_cases hki : k = i
        · subst hki
          rw [ite_eq_left rfl]
          apply sumListNat_congr; intro l _
          by_cases hli : l = k
          · subst hli; simp
          · have hne : x k + x k ≠ x k + x l := fun h => by
              rcases (sidon_eq_iff hx k k k l).mp h with ⟨_, h2⟩ | ⟨_, h2⟩
              · exact hli h2
              · exact hli h2
            rw [ite_eq_right hne, ite_eq_right hli]
        · rw [ite_eq_right hki]
          have hz : sumList (FinIndex.elems : List (Fin M)) (fun _ => 0) = 0 := by
            rw [sumListNat_const, Nat.mul_zero]
          rw [← hz]
          apply sumListNat_congr; intro l _
          have hne : x i + x i ≠ x k + x l := fun h => by
            rcases (sidon_eq_iff hx i i k l).mp h with ⟨h1', _⟩ | ⟨h1', _⟩
            · exact hki h1'
            · exact hki h1'
          rw [ite_eq_right hne]
          exact hz
      rw [h1, sumFinNat_ite_eq, sumFinNat_ite_eq]
    · rw [ite_eq_right hij]
      have h2 :
          sumFin (fun k : Fin M => sumFin (fun l : Fin M =>
              if x i + x j = x k + x l then 1 else 0)) =
            sumFin (fun k : Fin M =>
              (if k = i then sumFin (fun l : Fin M => if l = j then 1 else 0) else 0) +
              (if k = j then sumFin (fun l : Fin M => if l = i then 1 else 0) else 0)) := by
        unfold sumFin
        apply sumListNat_congr; intro k _
        by_cases hki : k = i
        · subst hki
          have hkj : k ≠ j := hij
          rw [ite_eq_left rfl, ite_eq_right hkj, Nat.add_zero]
          apply sumListNat_congr; intro l _
          by_cases hlj : l = j
          · subst hlj; simp
          · have hne : x k + x j ≠ x k + x l := fun h => by
              rcases (sidon_eq_iff hx k j k l).mp h with ⟨_, h2⟩ | ⟨h1, _⟩
              · exact hlj h2
              · exact hij h1
            rw [ite_eq_right hne, ite_eq_right hlj]
        · by_cases hkj : k = j
          · subst hkj
            rw [ite_eq_right hki, ite_eq_left rfl, Nat.zero_add]
            apply sumListNat_congr; intro l _
            by_cases hli : l = i
            · subst hli; simp [FinGroup.add_comm]
            · have hne : x i + x k ≠ x k + x l := fun h => by
                rcases (sidon_eq_iff hx i k k l).mp h with ⟨h1, _⟩ | ⟨_, h2⟩
                · exact hki h1
                · exact hli h2
              rw [ite_eq_right hne, ite_eq_right hli]
          · rw [ite_eq_right hki, ite_eq_right hkj, Nat.zero_add]
            have hz : sumList (FinIndex.elems : List (Fin M)) (fun _ => 0) = 0 := by
              rw [sumListNat_const, Nat.mul_zero]
            rw [← hz]
            apply sumListNat_congr; intro l _
            have hne : x i + x j ≠ x k + x l := fun h => by
              rcases (sidon_eq_iff hx i j k l).mp h with ⟨h1, _⟩ | ⟨h1, _⟩
              · exact hki h1
              · exact hkj h1
            rw [ite_eq_right hne]
            exact hz
      have hadd :
          sumFin (fun k : Fin M =>
              (if k = i then sumFin (fun l : Fin M => if l = j then 1 else 0) else 0) +
              (if k = j then sumFin (fun l : Fin M => if l = i then 1 else 0) else 0)) =
            sumFin (fun k : Fin M => if k = i then sumFin (fun l : Fin M => if l = j then 1 else 0) else 0) +
            sumFin (fun k : Fin M => if k = j then sumFin (fun l : Fin M => if l = i then 1 else 0) else 0) :=
        sumListNat_add FinIndex.elems _ _
      rw [h2, hadd, sumFinNat_ite_eq, sumFinNat_ite_eq, sumFinNat_ite_eq, sumFinNat_ite_eq]
  have hsum :
      additiveEnergy x + sumFin (fun i : Fin M => sumFin (fun j : Fin M => if i = j then 1 else 0)) =
        sumFin (fun _ : Fin M => sumFin (fun _ : Fin M => 2)) := by
    unfold additiveEnergy
    have h1 :
        sumFin (fun i : Fin M => sumFin (fun j : Fin M =>
            sumFin (fun k : Fin M => sumFin (fun l : Fin M => if x i + x j = x k + x l then 1 else 0)))) +
          sumFin (fun i : Fin M => sumFin (fun j : Fin M => if i = j then 1 else 0)) =
        sumFin (fun i : Fin M => sumFin (fun j : Fin M =>
            sumFin (fun k : Fin M => sumFin (fun l : Fin M => if x i + x j = x k + x l then 1 else 0)) +
            (if i = j then 1 else 0))) := by
      unfold sumFin
      rw [← sumListNat_add]
      apply sumListNat_congr; intro i _
      rw [← sumListNat_add]
    rw [h1]
    unfold sumFin
    apply sumListNat_congr; intro i _
    apply sumListNat_congr; intro j _
    exact hinner i j
  have hdiag : sumFin (fun i : Fin M => sumFin (fun j : Fin M => if i = j then 1 else 0)) = M := by
    have h1 : sumFin (fun i : Fin M => sumFin (fun j : Fin M => if i = j then 1 else 0)) =
        sumFin (fun _ : Fin M => 1) := by
      unfold sumFin
      apply sumListNat_congr; intro i _
      have hswap : sumList (FinIndex.elems : List (Fin M)) (fun j => if i = j then 1 else 0) =
          sumList (FinIndex.elems : List (Fin M)) (fun j => if j = i then 1 else 0) := by
        apply sumListNat_congr; intro j _
        by_cases hij : i = j
        · subst hij; simp
        · have hji : j ≠ i := fun h => hij h.symm; simp [hij, hji]
      rw [hswap]
      exact sumFinNat_ite_eq i (fun _ => 1)
    rw [h1, sumFinNat_const, finIndex_card_fin, Nat.mul_one]
  have htot : sumFin (fun _ : Fin M => sumFin (fun _ : Fin M => 2)) = 2 * M ^ 2 := by
    have hconst : sumFin (fun _ : Fin M => sumFin (fun _ : Fin M => 2)) =
        sumFin (fun _ : Fin M => M * 2) := by
      unfold sumFin
      apply sumListNat_congr; intro _ _
      change sumFin (fun _ : Fin M => 2) = M * 2
      rw [sumFinNat_const, finIndex_card_fin]
    rw [hconst, sumFinNat_const, finIndex_card_fin, Nat.pow_two]
    ac_rfl
  rw [hdiag, htot] at hsum
  exact hsum

theorem sidon_additive_energy_exact {M : Nat} {G : Type u} [FinGroup G] [DecidableEq G]
    (x : Fin M → G) (hx : IsSidonB2 x) :
    additiveEnergy x = 2 * M ^ 2 - M :=
  Nat.eq_sub_of_add_eq (sidon_additive_energy_add_eq x hx)

theorem sidon_additive_energy_ring {R : Type v} [CommRing R] {M : Nat} {G : Type u} [FinGroup G] [DecidableEq G]
    (x : Fin M → G) (hx : IsSidonB2 x) :
    (additiveEnergy x : R) = (2 : R) * (M : R) ^ 2 - (M : R) := by
  have h := sidon_additive_energy_add_eq x hx
  have hcast := congrArg (Nat.cast : Nat → R) h
  rw [natCast_add, natCast_mul, Nat.pow_two M, natCast_mul M M, ← pow_two (M : R)] at hcast
  have h2 : (Nat.cast 2 : R) = (2 : R) := rfl
  rw [h2] at hcast
  apply add_left_cancel (a := (M : R))
  rw [CommRing.add_comm (M : R) (additiveEnergy x : R), hcast,
    CommRing.add_comm (M : R) ((2 : R) * (M : R) ^ 2 - (M : R)), sub_add_cancel]

/-- Difference energy `E_diff(x) = #{(i,j,k,l) : x_i - x_j = x_k - x_l}`. -/
def diffEnergy {M : Nat} {G : Type u} [DecidableEq G] [Add G] [Neg G] (x : Fin M → G) : Nat :=
  sumFin (fun i : Fin M => sumFin (fun j : Fin M =>
    sumFin (fun k : Fin M => sumFin (fun l : Fin M =>
      if x i + -x j = x k + -x l then 1 else 0))))

/-- **Theorem 3.4 (`exp58` `B_2` Difference Energy Identity `E_diff = 2 M^2 - M`)**:
    `x_i - x_j = x_k - x_l ↔ x_i + x_l = x_k + x_j`, forcing `diffEnergy x = 2 * M^2 - M`. -/
theorem sidon_diff_energy_exact {M : Nat} {G : Type u} [FinGroup G] [DecidableEq G]
    (x : Fin M → G) (hx : IsSidonB2 x) :
    diffEnergy x = 2 * M ^ 2 - M := by
  have hiff : ∀ i j k l : Fin M, x i + -x j = x k + -x l ↔ x i + x l = x k + x j := by
    intro i j k l
    constructor
    · intro h
      have h1 := congrArg (· + (x j + x l)) h
      have hl : (x i + -x j) + (x j + x l) = x i + x l := by
        rw [FinGroup.add_assoc, ← FinGroup.add_assoc (-x j) (x j) (x l),
          FinGroup.add_left_neg, FinGroup.zero_add]
      have hr : (x k + -x l) + (x j + x l) = x k + x j := by
        rw [FinGroup.add_comm (x j) (x l), FinGroup.add_assoc,
          ← FinGroup.add_assoc (-x l) (x l) (x j), FinGroup.add_left_neg, FinGroup.zero_add]
      rwa [hl, hr] at h1
    · intro h
      have h1 := congrArg (· + (-x j + -x l)) h
      have hl : (x i + x l) + (-x j + -x l) = x i + -x j := by
        rw [FinGroup.add_comm (-x j) (-x l), FinGroup.add_assoc,
          ← FinGroup.add_assoc (x l) (-x l) (-x j), fg_add_right_neg, FinGroup.zero_add]
      have hr : (x k + x j) + (-x j + -x l) = x k + -x l := by
        rw [FinGroup.add_assoc, ← FinGroup.add_assoc (x j) (-x j) (-x l),
          fg_add_right_neg, FinGroup.zero_add]
      rwa [hl, hr] at h1
  have hdiff_eq2 : diffEnergy x = additiveEnergy x := by
    unfold diffEnergy additiveEnergy
    unfold sumFin
    apply sumListNat_congr; intro i _
    have hrew :
        sumList (FinIndex.elems : List (Fin M)) (fun j => sumList FinIndex.elems (fun k =>
          sumList FinIndex.elems (fun l => if x i + -x j = x k + -x l then 1 else 0))) =
        sumList FinIndex.elems (fun j => sumList FinIndex.elems (fun k =>
          sumList FinIndex.elems (fun l => if x i + x l = x k + x j then 1 else 0))) := by
      apply sumListNat_congr; intro j _
      apply sumListNat_congr; intro k _
      apply sumListNat_congr; intro l _
      by_cases h : x i + -x j = x k + -x l
      · have h' := (hiff i j k l).mp h
        simp only [h, h', ite_true]
      · have h' : x i + x l ≠ x k + x j := fun h2 => h ((hiff i j k l).mpr h2)
        simp only [h, h', ite_false]
    have hp1 :
        sumList (FinIndex.elems : List (Fin M)) (fun j => sumList FinIndex.elems (fun k =>
          sumList FinIndex.elems (fun l => if x i + x l = x k + x j then 1 else 0))) =
        sumList (FinIndex.elems : List (Fin M)) (fun k => sumList FinIndex.elems (fun j =>
          sumList FinIndex.elems (fun l => if x i + x l = x k + x j then 1 else 0))) :=
      sumListNat_comm FinIndex.elems FinIndex.elems _
    have hp2 :
        sumList (FinIndex.elems : List (Fin M)) (fun k => sumList FinIndex.elems (fun j =>
            sumList FinIndex.elems (fun l => if x i + x l = x k + x j then 1 else 0))) =
          sumList FinIndex.elems (fun k => sumList FinIndex.elems (fun l =>
            sumList FinIndex.elems (fun j => if x i + x l = x k + x j then 1 else 0))) :=
      sumListNat_congr (fun _ _ => sumListNat_comm FinIndex.elems FinIndex.elems _)
    have hp3 :
        sumList (FinIndex.elems : List (Fin M)) (fun k => sumList FinIndex.elems (fun l =>
            sumList FinIndex.elems (fun j => if x i + x l = x k + x j then 1 else 0))) =
          sumList FinIndex.elems (fun l => sumList FinIndex.elems (fun k =>
            sumList FinIndex.elems (fun j => if x i + x l = x k + x j then 1 else 0))) :=
      sumListNat_comm FinIndex.elems FinIndex.elems _
    have hp4 :
        sumList (FinIndex.elems : List (Fin M)) (fun l => sumList FinIndex.elems (fun k =>
            sumList FinIndex.elems (fun j => if x i + x l = x k + x j then 1 else 0))) =
          sumList FinIndex.elems (fun l => sumList FinIndex.elems (fun j =>
            sumList FinIndex.elems (fun k => if x i + x l = x k + x j then 1 else 0))) :=
      sumListNat_congr (fun _ _ => sumListNat_comm FinIndex.elems FinIndex.elems _)
    have hp5 :
        sumList (FinIndex.elems : List (Fin M)) (fun l => sumList FinIndex.elems (fun j =>
            sumList FinIndex.elems (fun k => if x i + x l = x k + x j then 1 else 0))) =
          sumList FinIndex.elems (fun l => sumList FinIndex.elems (fun j =>
            sumList FinIndex.elems (fun k => if x i + x l = x j + x k then 1 else 0))) := by
      apply sumListNat_congr; intro l _
      apply sumListNat_congr; intro j _
      apply sumListNat_congr; intro k _
      by_cases h : x i + x l = x k + x j
      · have h' : x i + x l = x j + x k := by rwa [FinGroup.add_comm (x j) (x k)]
        rw [ite_eq_left h, ite_eq_left h']
      · have h' : x i + x l ≠ x j + x k := fun h2 => h (by rwa [FinGroup.add_comm (x k) (x j)])
        rw [ite_eq_right h, ite_eq_right h']
    exact hrew.trans (hp1.trans (hp2.trans (hp3.trans (hp4.trans hp5))))
  rw [hdiff_eq2]
  exact sidon_additive_energy_exact x hx

end SidonAndWelch

/-- Bilinear bicharacter on `FinGroup G` (linearity and orthogonality in both slots). -/
structure BilinearBicharacter (G : Type u) (A : Type v) [FinGroup G] [DecidableEq G] [CommRing A]
    extends Bicharacter G A where
  ψ_zero_right : ∀ ξ : G, ψ ξ 0 = 1
  ψ_add_right : ∀ ξ h1 h2 : G, ψ ξ (h1 + h2) = ψ ξ h1 * ψ ξ h2
  ψ_ortho_left : ∀ h : G, sumFin (fun ξ : G => ψ ξ h) = if h = 0 then (FinIndex.card G : A) else 0

section SidonFourier

variable {G : Type u} {A : Type v} [FinGroup G] [DecidableEq G] [CommRing A]

private theorem bichar_neg_flip (B : BilinearBicharacter G A) (ξ h : G) :
    B.ψ (-ξ) h = B.ψ ξ (-h) := by
  have h1 : B.ψ (-ξ) h * B.ψ ξ h = 1 := by
    rw [← B.ψ_add_left, FinGroup.add_left_neg, B.ψ_zero_left]
  have h2 : B.ψ ξ h * B.ψ ξ (-h) = 1 := by
    rw [← B.ψ_add_right, fg_add_right_neg, B.ψ_zero_right]
  calc
    B.ψ (-ξ) h = B.ψ (-ξ) h * (B.ψ ξ h * B.ψ ξ (-h)) := by rw [h2, mul_one]
    _ = (B.ψ (-ξ) h * B.ψ ξ h) * B.ψ ξ (-h) := by rw [CommRing.mul_assoc]
    _ = B.ψ ξ (-h) := by rw [h1, CommRing.one_mul]

/-- Subset Fourier transform `Ŵ(ξ) = ∑_{i ∈ Fin M} ψ(ξ, x_i)`. -/
def subsetFourier {M : Nat} (B : BilinearBicharacter G A) (x : Fin M → G) (ξ : G) : A :=
  sumFin (fun i : Fin M => B.ψ ξ (x i))

/-- **Theorem 3.5 (`exp58` Sidon Parseval 2nd-Moment & Zero-Excess 4th-Moment Identities)**:
    For any `B_2` Sidon map `x : Fin M → G` and bilinear bicharacter `B`:
    1) `∑_{ξ ∈ G} Ŵ(ξ) Ŵ(-ξ) = |G| * M`,
    2) `∑_{ξ ∈ G} (Ŵ(ξ) Ŵ(-ξ))^2 = |G| * (2 M^2 - M)`. -/
theorem sidon_fourier_parseval_second {M : Nat} (B : BilinearBicharacter G A)
    (x : Fin M → G) (hx : IsSidonB2 x) :
    sumFin (fun ξ : G => subsetFourier B x ξ * subsetFourier B x (-ξ)) =
      (FinIndex.card G : A) * (M : A) := by
  unfold subsetFourier
  have hexp :
      sumFin (fun ξ : G =>
          sumFin (fun i : Fin M => B.ψ ξ (x i)) * sumFin (fun j : Fin M => B.ψ (-ξ) (x j))) =
        sumFin (fun i : Fin M => sumFin (fun j : Fin M =>
          sumFin (fun ξ : G => B.ψ ξ (x i + -x j)))) := by
    have h1 :
        sumFin (fun ξ : G =>
            sumFin (fun i : Fin M => B.ψ ξ (x i)) * sumFin (fun j : Fin M => B.ψ (-ξ) (x j))) =
          sumFin (fun ξ : G => sumFin (fun i : Fin M => sumFin (fun j : Fin M =>
            B.ψ ξ (x i + -x j)))) := by
      apply sumFin_congr; intro ξ
      rw [sumFin_mul_sumFin]
      apply sumFin_congr; intro i
      apply sumFin_congr; intro j
      rw [bichar_neg_flip, ← B.ψ_add_right]
    rw [h1, sumFin_comm]
    apply sumFin_congr; intro i
    rw [sumFin_comm]
  rw [hexp]
  have hdiag :
      sumFin (fun i : Fin M => sumFin (fun j : Fin M =>
          sumFin (fun ξ : G => B.ψ ξ (x i + -x j)))) =
        sumFin (fun _ : Fin M => (FinIndex.card G : A)) := by
    apply sumFin_congr; intro i
    have h2 :
        sumFin (fun j : Fin M => sumFin (fun ξ : G => B.ψ ξ (x i + -x j))) =
          sumFin (fun j : Fin M => if j = i then (FinIndex.card G : A) else 0) := by
      apply sumFin_congr; intro j
      rw [B.ψ_ortho_left]
      by_cases hji : j = i
      · subst hji; simp [fg_add_right_neg]
      · have hne : x i + -x j ≠ 0 := by
          intro h
          have heq : -x i = -x j := fg_neg_eq_of_add_eq_zero h
          have heq' := congrArg (-·) heq
          rw [fg_neg_neg, fg_neg_neg] at heq'
          exact hji (sidon_injective hx heq').symm
        simp [hne, hji]
    rw [h2, sumFin_ite_eq]
  rw [hdiag, sumFin_const, finIndex_card_fin, CommRing.mul_comm]

private theorem natCast_sumList {α : Type u} {R : Type v} [CommRing R]
    (xs : List α) (f : α → Nat) :
    ((sumList xs f : Nat) : R) = sumList xs (fun x => (f x : R)) := by
  induction xs with
  | nil => exact CommRing.natCast_zero
  | cons a as ih =>
    simp only [sumList_cons, natCast_add, ih]

private theorem natCast_sumFin {α : Type u} [FinIndex α] {R : Type v} [CommRing R]
    (f : α → Nat) :
    ((sumFin f : Nat) : R) = sumFin (fun x => (f x : R)) :=
  natCast_sumList FinIndex.elems f

theorem sidon_fourier_parseval_fourth_moment {M : Nat} (B : BilinearBicharacter G A)
    (x : Fin M → G) (hx : IsSidonB2 x) :
    sumFin (fun ξ : G => (subsetFourier B x ξ * subsetFourier B x (-ξ)) ^ 2) =
      (FinIndex.card G : A) * ((2 : A) * (M : A) ^ 2 - (M : A)) := by
  unfold subsetFourier
  have hexp :
      sumFin (fun ξ : G =>
          (sumFin (fun i : Fin M => B.ψ ξ (x i)) * sumFin (fun j : Fin M => B.ψ (-ξ) (x j))) ^ 2) =
        sumFin (fun i : Fin M => sumFin (fun j : Fin M =>
          sumFin (fun k : Fin M => sumFin (fun l : Fin M =>
            sumFin (fun ξ : G => B.ψ ξ ((x i + x k) + -(x j + x l))))))) := by
    have h1 :
        sumFin (fun ξ : G =>
            (sumFin (fun i => B.ψ ξ (x i)) * sumFin (fun j => B.ψ (-ξ) (x j))) ^ 2) =
          sumFin (fun ξ : G => sumFin (fun i => sumFin (fun j =>
            sumFin (fun k => sumFin (fun l => B.ψ ξ ((x i + x k) + -(x j + x l))))))) := by
      apply sumFin_congr; intro ξ
      rw [pow_two, sumFin_mul_sumFin]
      have hsub :
          sumFin (fun i : Fin M => sumFin (fun j : Fin M =>
              B.ψ ξ (x i) * B.ψ (-ξ) (x j))) *
            sumFin (fun k : Fin M => sumFin (fun l : Fin M =>
              B.ψ ξ (x k) * B.ψ (-ξ) (x l))) =
          sumFin (fun i : Fin M => sumFin (fun j : Fin M =>
            sumFin (fun k : Fin M => sumFin (fun l : Fin M =>
              B.ψ ξ (x i) * B.ψ (-ξ) (x j) * (B.ψ ξ (x k) * B.ψ (-ξ) (x l)))))) := by
        rw [← sumFin_mul_right]
        apply sumFin_congr; intro i
        rw [← sumFin_mul_right]
        apply sumFin_congr; intro j
        rw [← sumFin_mul_left]
        apply sumFin_congr; intro k
        rw [← sumFin_mul_left]
      rw [hsub]
      apply sumFin_congr; intro i
      apply sumFin_congr; intro j
      apply sumFin_congr; intro k
      apply sumFin_congr; intro l
      rw [bichar_neg_flip B ξ (x j), bichar_neg_flip B ξ (x l)]
      have hcomm : B.ψ ξ (x i) * B.ψ ξ (-x j) * (B.ψ ξ (x k) * B.ψ ξ (-x l)) =
          (B.ψ ξ (x i) * B.ψ ξ (x k)) * (B.ψ ξ (-x j) * B.ψ ξ (-x l)) := by ac_rfl
      rw [hcomm, ← B.ψ_add_right, ← B.ψ_add_right, ← B.ψ_add_right, fg_neg_add]
    rw [h1, sumFin_comm]
    apply sumFin_congr; intro i
    rw [sumFin_comm]
    apply sumFin_congr; intro j
    rw [sumFin_comm]
    apply sumFin_congr; intro k
    rw [sumFin_comm]
  rw [hexp]
  have hiff : ∀ a b : G, a + -b = 0 ↔ a = b := by
    intro a b
    constructor
    · intro h
      have h1 := fg_neg_eq_of_add_eq_zero h
      have h2 := congrArg (-·) h1
      rw [fg_neg_neg, fg_neg_neg] at h2
      exact h2
    · intro h; subst h; exact fg_add_right_neg a
  have hcollapse :
      sumFin (fun i : Fin M => sumFin (fun j : Fin M =>
          sumFin (fun k : Fin M => sumFin (fun l : Fin M =>
            sumFin (fun ξ : G => B.ψ ξ ((x i + x k) + -(x j + x l))))))) =
        (FinIndex.card G : A) * (additiveEnergy x : A) := by
    have h1 :
        sumFin (fun i : Fin M => sumFin (fun j : Fin M =>
            sumFin (fun k : Fin M => sumFin (fun l : Fin M =>
              sumFin (fun ξ : G => B.ψ ξ ((x i + x k) + -(x j + x l))))))) =
          sumFin (fun i : Fin M => sumFin (fun k : Fin M =>
            sumFin (fun j : Fin M => sumFin (fun l : Fin M =>
              if x i + x k = x j + x l then (FinIndex.card G : A) else 0)))) := by
      apply sumFin_congr; intro i
      rw [sumFin_comm]
      apply sumFin_congr; intro k
      apply sumFin_congr; intro j
      apply sumFin_congr; intro l
      rw [B.ψ_ortho_left]
      by_cases heq : x i + x k = x j + x l
      · have hz := (hiff (x i + x k) (x j + x l)).mpr heq
        rw [ite_eq_left hz, ite_eq_left heq]
      · have hnz : (x i + x k) + -(x j + x l) ≠ 0 :=
          fun h => heq ((hiff (x i + x k) (x j + x l)).mp h)
        rw [ite_eq_right hnz, ite_eq_right heq]
    rw [h1]
    have hpull :
        sumFin (fun i : Fin M => sumFin (fun k : Fin M =>
            sumFin (fun j : Fin M => sumFin (fun l : Fin M =>
              if x i + x k = x j + x l then (FinIndex.card G : A) else 0)))) =
          (FinIndex.card G : A) * (additiveEnergy x : A) := by
      unfold additiveEnergy
      rw [natCast_sumFin, ← sumFin_mul_left]
      apply sumFin_congr; intro i
      rw [natCast_sumFin, ← sumFin_mul_left]
      apply sumFin_congr; intro k
      rw [natCast_sumFin, ← sumFin_mul_left]
      apply sumFin_congr; intro j
      rw [natCast_sumFin, ← sumFin_mul_left]
      apply sumFin_congr; intro l
      by_cases heq : x i + x k = x j + x l
      · rw [ite_eq_left heq, ite_eq_left heq, natCast_one, mul_one]
      · rw [ite_eq_right heq, ite_eq_right heq, CommRing.natCast_zero, mul_zero]
    exact hpull
  rw [hcollapse, sidon_additive_energy_ring x hx]

/-- **Theorem 3.6 (`exp58` Sidon Nonzero Frequency 4th-Moment Exact Formula)**:
    Separating `ξ = 0` (`Ŵ(0) = M`) yields
    `∑_{ξ ≠ 0} (Ŵ(ξ) Ŵ(-ξ))^2 = |G| * (2 M^2 - M) - M^4` (and `= M^3 * (M - 1)` when `|G| = M^2`). -/
theorem sidon_nonzero_fourth_moment {M : Nat} (B : BilinearBicharacter G A)
    (x : Fin M → G) (hx : IsSidonB2 x) :
    sumFin (fun ξ : G => if ξ = 0 then 0 else (subsetFourier B x ξ * subsetFourier B x (-ξ)) ^ 2) =
      (FinIndex.card G : A) * ((2 : A) * (M : A) ^ 2 - (M : A)) - (M : A) ^ 4 := by
  have hsp := sumFin_split_elem (0 : G) (fun ξ => (subsetFourier B x ξ * subsetFourier B x (-ξ)) ^ 2)
  have h0 : subsetFourier B x (0 : G) = (M : A) := by
    unfold subsetFourier
    have h1 : sumFin (fun i : Fin M => B.ψ 0 (x i)) = sumFin (fun _ : Fin M => (1 : A)) := by
      apply sumFin_congr; intro i; exact B.ψ_zero_left (x i)
    rw [h1, sumFin_const, finIndex_card_fin, mul_one]
  have hneg0 : subsetFourier B x (-(0 : G)) = (M : A) := by
    rw [fg_neg_zero]; exact h0
  have h00 : (subsetFourier B x 0 * subsetFourier B x (-0)) ^ 2 = (M : A) ^ 4 := by
    rw [h0, hneg0, pow_two ((M : A) * (M : A)), pow_four (M : A)]
    ac_rfl
  rw [h00, sidon_fourier_parseval_fourth_moment B x hx] at hsp
  apply add_left_cancel (a := (M : A) ^ 4)
  rw [← hsp, CommRing.add_comm ((M : A) ^ 4) _, sub_add_cancel]

/-- **Theorem 3.7 (`exp58` `D_{B2}` Flat-Spectrum Arithmetic Identity at `N_dom = M^2`)**:
    When `N_dom = M^2` (as in `D_{B2} ⊂ F_q[T]_{< 2k}` with `M = q^k`),
    `M^2 * (2 M^2 - M) - M^4 = M^3 * (M - 1)` and `M^2 * M - M^2 = M^2 * (M - 1)`. -/
theorem db2_flat_spectrum_N_sq_identities {R : Type w} [CommRing R] (M : R) :
    (M ^ 2 * ((2 : R) * M ^ 2 - M) - M ^ 4 = M ^ 3 * (M - 1)) ∧
    (M ^ 2 * M - M ^ 2 = M ^ 2 * (M - 1)) := by
  constructor
  · have h2 : M ^ 2 * ((2 : R) * M ^ 2 - M) - M ^ 4 =
        ((M * M) * (M * M) + (M * M) * (M * M) - M * M * M) - (M * M) * (M * M) := by
      rw [pow_two, pow_four, mul_sub, two_mul, CommRing.left_distrib]
      ac_rfl
    have h1 : ((M * M) * (M * M) + (M * M) * (M * M) - M * M * M) - (M * M) * (M * M) =
        (M * M) * (M * M) - M * M * M := by
      simp only [CommRing.sub_eq_add_neg]
      have hre : ((M * M) * (M * M) + (M * M) * (M * M) + -(M * M * M)) + -((M * M) * (M * M)) =
          ((M * M) * (M * M) + -(M * M * M)) + ((M * M) * (M * M) + -((M * M) * (M * M))) := by ac_rfl
      rw [hre, add_right_neg, add_zero]
    have h3 : M ^ 3 * (M - 1) = (M * M) * (M * M) - M * M * M := by
      rw [pow_three, mul_sub, mul_one]
      ac_rfl
    rw [h2, h1, h3]
  · rw [mul_sub, mul_one, pow_two]

end SidonFourier

section WelchFloor

/-- **Theorem 3.8 (`exp58` Sharp Universal Welch Floor Bound)**:
    For any finite group `G`, non-zero frequency energies `e : G → R` (`0 ≤ e ξ ≤ E_max` for `ξ ≠ 0`)
    summing to `M_nz`, we have `((|G| - 1 : Nat) : R) * E_max ≥ M_nz`.
    In the `D_{B2}` ambient regime `|G| = M^2` (`M ≥ 2`), `((M + 1 : Rat) * E_max ≥ (M : Rat)^2)`. -/
theorem welch_floor_bound {G : Type u} {R : Type v} [FinGroup G] [DecidableEq G] [LinearOrderedCommRing R]
    (e : G → R) (E_max M_nz : R)
    (he_le : ∀ ξ : G, ξ ≠ 0 → e ξ ≤ E_max)
    (hsum : sumFin (fun ξ : G => if ξ = 0 then 0 else e ξ) = M_nz) :
    M_nz ≤ ((FinIndex.card G - 1 : Nat) : R) * E_max := by
  have hle : sumFin (fun ξ : G => if ξ = 0 then (0 : R) else e ξ) ≤
      sumFin (fun ξ : G => if ξ = 0 then (0 : R) else E_max) := by
    apply sumFin_le_sumFin; intro ξ
    by_cases h0 : ξ = 0
    · simp only [h0, ite_true, LinearOrderedCommRing.le_refl]
    · simp only [h0, ite_false, he_le ξ h0]
  have hconst : sumFin (fun ξ : G => if ξ = 0 then (0 : R) else E_max) =
      ((FinIndex.card G - 1 : Nat) : R) * E_max := by
    have hsp := sumFin_split_elem (0 : G) (fun _ : G => E_max)
    rw [sumFin_const] at hsp
    have h0' : sumFin (fun ξ : G => if ξ = 0 then (0 : R) else E_max) =
        sumFin (fun ξ : G => if ξ = (0 : G) then 0 else E_max) := rfl
    have hcard_ge : 1 ≤ FinIndex.card G := by
      have hmem : (0 : G) ∈ (FinIndex.elems : List G) := FinIndex.mem_elems 0
      unfold FinIndex.card
      cases h : (FinIndex.elems : List G) with
      | nil => rw [h] at hmem; cases hmem
      | cons _ _ => simp
    have hadd_nat : FinIndex.card G = 1 + (FinIndex.card G - 1) := by omega
    have hcast : (FinIndex.card G : R) = 1 + ((FinIndex.card G - 1 : Nat) : R) := by
      calc
        (FinIndex.card G : R) = ((1 + (FinIndex.card G - 1) : Nat) : R) :=
          congrArg Nat.cast hadd_nat
        _ = 1 + ((FinIndex.card G - 1 : Nat) : R) := by rw [natCast_add, natCast_one]
    rw [hcast, right_distrib, CommRing.one_mul] at hsp
    apply add_left_cancel (a := E_max)
    rw [← hsp]
  rw [hsum, hconst] at hle
  exact hle

theorem welch_floor_rat_M_sq (M : Nat) (hM : 2 ≤ M) (E_max : Rat)
    (hW : ((M : Rat) * ((M * M : Nat) - M)) ≤ ((M * M - 1 : Nat) : Rat) * E_max) :
    (M : Rat) ^ 2 ≤ ((M + 1 : Nat) : Rat) * E_max := by
  have hm1_pos : (0 : Rat) < ((M - 1 : Nat) : Rat) := by
    exact Rat.natCast_pos.mpr (by omega)
  have hfacL : (M : Rat) * ((M * M : Nat) - M) = ((M - 1 : Nat) : Rat) * ((M : Rat) ^ 2) := by
    have hcast : ((M - 1 : Nat) : Rat) = (M : Rat) - 1 := by
      have hm : M = (M - 1) + 1 := by omega
      have hcm : (M : Rat) = ((M - 1 : Nat) : Rat) + 1 := by
        calc
          (M : Rat) = (((M - 1) + 1 : Nat) : Rat) := congrArg Nat.cast hm
          _ = ((M - 1 : Nat) : Rat) + 1 := by rw [natCast_add, natCast_one]
      rw [hcm, add_sub_cancel]
    have hsub : ((M * M : Nat) : Rat) - (M : Rat) = (M : Rat) * (M : Rat) - (M : Rat) := by
      rw [natCast_mul]
    rw [hcast, pow_two]
    calc
      (M : Rat) * (((M * M : Nat) : Rat) - (M : Rat))
          = (M : Rat) * ((M : Rat) * (M : Rat) - (M : Rat)) := by rw [hsub]
      _ = ((M : Rat) - 1) * ((M : Rat) * (M : Rat)) := by
          rw [mul_sub, sub_mul, CommRing.one_mul]
  have hfacR : ((M * M - 1 : Nat) : Rat) = ((M - 1 : Nat) : Rat) * ((M + 1 : Nat) : Rat) := by
    have hnat : M * M - 1 = (M - 1) * (M + 1) := by
      have hm1 : M = (M - 1) + 1 := by omega
      have hm2 : M * M = (M - 1) * (M + 1) + 1 := by
        calc
          M * M = ((M - 1) + 1) * ((M - 1) + 1) := by rw [← hm1]
          _ = (M - 1) * (M - 1) + (M - 1) + (M - 1) + 1 := by
              rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.one_mul, Nat.mul_one]; omega
          _ = (M - 1) * ((M - 1) + 2) + 1 := by rw [Nat.mul_add]; omega
          _ = (M - 1) * (M + 1) + 1 := by rw [show (M - 1) + 2 = M + 1 by omega]
      omega
    rw [hnat, natCast_mul]
  rw [hfacL, hfacR, CommRing.mul_assoc] at hW
  exact Rat.le_of_mul_le_mul_left hW hm1_pos

end WelchFloor

/-! #### Concrete `Eisenstein` `Fin 3` Character Witness & `decide` `B_2` Sidon Witnesses (`exp58`) -/

section ConcreteWitnesses

/-- Concrete additive `Fin 3` character `ψ_3(x, y) = ω^{(x * y) % 3}` in `Eisenstein` (`Z[ω]`). -/
def psiFin3 (x y : Fin 3) : Eisenstein :=
  Eisenstein.omega ^ ((x.val * y.val) % 3)

private theorem fin3_cases (x : Fin 3) :
    x = ⟨0, by decide⟩ ∨ x = ⟨1, by decide⟩ ∨ x = ⟨2, by decide⟩ := by
  rcases x with ⟨v, hv⟩
  have h : v = 0 ∨ v = 1 ∨ v = 2 := by omega
  rcases h with rfl | rfl | rfl
  · exact Or.inl rfl
  · exact Or.inr (Or.inl rfl)
  · exact Or.inr (Or.inr rfl)

/-- **Theorem 3.9 (Concrete `Eisenstein` `Fin 3` Character Orthogonality & Parseval Witness)**:
    `∑_{x ∈ Fin 3} ω^{(x * y) % 3} = if y = 0 then 3 else 0` in `Z[ω]`. -/
theorem eisenstein_fin3_ortho (y : Fin 3) :
    sumFin (fun x : Fin 3 => psiFin3 x y) = if y = 0 then (3 : Eisenstein) else 0 := by
  rcases fin3_cases y with rfl | rfl | rfl <;> rfl

/-- Concrete `Fin 7` Singer `B_2` Sidon witness `{0, 1, 3} ⊂ Z/7Z`. -/
def singerFin7 : Fin 3 → Fin 7
  | ⟨0, _⟩ => ⟨0, by decide⟩
  | ⟨1, _⟩ => ⟨1, by decide⟩
  | ⟨2, _⟩ => ⟨3, by decide⟩

/-- Concrete `D_{B2}(k = 1)` witness `{A + T (A^2 mod T) : A ∈ F_3} ⊂ F_3 × F_3`. -/
def db2F3K1 : Fin 3 → Fin 3 × Fin 3
  | ⟨0, _⟩ => (⟨0, by decide⟩, ⟨0, by decide⟩)
  | ⟨1, _⟩ => (⟨1, by decide⟩, ⟨1, by decide⟩)
  | ⟨2, _⟩ => (⟨2, by decide⟩, ⟨1, by decide⟩)

/-- **Theorem 3.10a (`exp58` Concrete Singer `Fin 7` `B_2` Sidon Energy = 15)**:
    Verified by `decide` + our general `sidon_additive_energy_exact` theorem (`2 * 3^2 - 3 = 15`). -/
theorem singerFin7_isSidon : IsSidonB2 singerFin7 := by
  intro i j k l
  rcases fin3_cases i with rfl | rfl | rfl <;> rcases fin3_cases j with rfl | rfl | rfl <;>
    rcases fin3_cases k with rfl | rfl | rfl <;> rcases fin3_cases l with rfl | rfl | rfl <;> decide

theorem singerFin7_energy_15 : additiveEnergy singerFin7 = 15 :=
  sidon_additive_energy_exact singerFin7 singerFin7_isSidon

/-- **Theorem 3.10b (`exp58` Concrete `F_3[T]` `D_{B2}(k=1)` Sidon Energy = 15)**:
    Verified by `decide` + our general `sidon_additive_energy_exact` theorem (`2 * 3^2 - 3 = 15`). -/
theorem db2F3K1_isSidon : IsSidonB2 db2F3K1 := by
  intro i j k l
  rcases fin3_cases i with rfl | rfl | rfl <;> rcases fin3_cases j with rfl | rfl | rfl <;>
    rcases fin3_cases k with rfl | rfl | rfl <;> rcases fin3_cases l with rfl | rfl | rfl <;> decide

theorem db2F3K1_energy_15 : additiveEnergy db2F3K1 = 15 :=
  sidon_additive_energy_exact db2F3K1 db2F3K1_isSidon

end ConcreteWitnesses

/-! #### Dual-`v` Parseval Conservation & Over-Modulated CRT Index Collapse (`exp96`) -/

section DualVCrt

/-- **Theorem 3.11 (`exp96` Dual-`v` Fourier Parseval Orthogonality)**:
    For any `FinGroup Gv` with bilinear bicharacter `B` over `ComplexPair R` satisfying
    `conj(ψ(v, τ)) = ψ(-v, τ)`:
    if `T1(v) = ∑_τ B1(τ) ψ(v, τ)` and `T2(v) = ∑_τ B2(τ) ψ(v, τ)`, then
    `∑_{v ∈ Gv} T1(v) * conj(T2(v)) = |Gv| * ∑_{τ ∈ Gv} B1(τ) * conj(B2(τ))`. -/
theorem dualv_parseval_conservation {Gv : Type u} {R : Type v} [FinGroup Gv] [DecidableEq Gv] [CommRing R]
    (B : BilinearBicharacter Gv (ComplexPair R))
    (hconj : ∀ v τ : Gv, ComplexPair.conj (B.ψ v τ) = B.ψ (-v) τ)
    (B1 B2 : Gv → ComplexPair R) :
    sumFin (fun v : Gv =>
      sumFin (fun τ1 : Gv => B1 τ1 * B.ψ v τ1) *
        ComplexPair.conj (sumFin (fun τ2 : Gv => B2 τ2 * B.ψ v τ2))) =
      (FinIndex.card Gv : ComplexPair R) *
        sumFin (fun τ : Gv => B1 τ * ComplexPair.conj (B2 τ)) := by
  have hexp :
      sumFin (fun v : Gv =>
          sumFin (fun τ1 : Gv => B1 τ1 * B.ψ v τ1) *
            ComplexPair.conj (sumFin (fun τ2 : Gv => B2 τ2 * B.ψ v τ2))) =
        sumFin (fun τ1 : Gv => sumFin (fun τ2 : Gv =>
          B1 τ1 * ComplexPair.conj (B2 τ2) * sumFin (fun v : Gv => B.ψ v (τ1 + -τ2)))) := by
    have h1 :
        sumFin (fun v : Gv =>
            sumFin (fun τ1 : Gv => B1 τ1 * B.ψ v τ1) *
              ComplexPair.conj (sumFin (fun τ2 : Gv => B2 τ2 * B.ψ v τ2))) =
          sumFin (fun v : Gv => sumFin (fun τ1 : Gv => sumFin (fun τ2 : Gv =>
            B1 τ1 * ComplexPair.conj (B2 τ2) * B.ψ v (τ1 + -τ2)))) := by
      apply sumFin_congr; intro v
      rw [ComplexPair.conj_sumFin, sumFin_mul_sumFin]
      apply sumFin_congr; intro τ1
      apply sumFin_congr; intro τ2
      rw [ComplexPair.conj_mul, hconj v τ2, bichar_neg_flip, B.ψ_add_right]
      ac_rfl
    rw [h1, sumFin_comm]
    apply sumFin_congr; intro τ1
    rw [sumFin_comm]
    apply sumFin_congr; intro τ2
    rw [sumFin_mul_left]
  rw [hexp, ← sumFin_mul_left]
  apply sumFin_congr; intro τ1
  have hinner :
      sumFin (fun τ2 : Gv => B1 τ1 * ComplexPair.conj (B2 τ2) * sumFin (fun v : Gv => B.ψ v (τ1 + -τ2))) =
        sumFin (fun τ2 : Gv => if τ2 = τ1 then
          (FinIndex.card Gv : ComplexPair R) * (B1 τ1 * ComplexPair.conj (B2 τ2)) else 0) := by
    apply sumFin_congr; intro τ2
    rw [B.ψ_ortho_left]
    by_cases heq : τ2 = τ1
    · subst heq
      simp only [fg_add_right_neg, ite_true]
      ac_rfl
    · have hne : τ1 + -τ2 ≠ 0 := by
        intro h
        have h1 := fg_neg_eq_of_add_eq_zero h
        have h2 := congrArg (-·) h1
        rw [fg_neg_neg, fg_neg_neg] at h2
        exact heq h2.symm
      simp only [hne, heq, ite_false, mul_zero]
  rw [hinner, sumFin_ite_eq]

private def natBezout (a b : Nat) : { p : Int × Int // (Nat.gcd a b : Int) = p.1 * a + p.2 * b } :=
  if hb0 : b = 0 then
    ⟨(1, 0), by subst hb0; simp [Nat.gcd_zero_right]⟩
  else
    let res := natBezout b (a % b)
    ⟨(res.1.2, res.1.1 - res.1.2 * ((a / b : Nat) : Int)), by
      have hgcd : (Nat.gcd a b : Int) = (Nat.gcd b (a % b) : Int) := by
        congr 1; rw [Nat.gcd_comm a b, Nat.gcd_rec b a, Nat.gcd_comm]
      have hc : ((a % b : Nat) : Int) + ((a / b : Nat) : Int) * (b : Int) = (a : Int) := by
        have h := Nat.div_add_mod a b
        have h1 := congrArg (Nat.cast : Nat → Int) h
        rw [Int.natCast_add, Int.natCast_mul, Int.add_comm, Int.mul_comm (b : Int)] at h1
        exact h1
      have hmod : ((a % b : Nat) : Int) = (a : Int) - ((a / b : Nat) : Int) * (b : Int) := by
        have hsub := congrArg (· - ((a / b : Nat) : Int) * (b : Int)) hc
        rwa [Int.add_sub_cancel] at hsub
      rcases res with ⟨⟨x, y⟩, hxy⟩
      dsimp only
      rw [hgcd, hxy, hmod, Int.mul_sub, Int.sub_mul, Int.mul_assoc]
      simp only [Int.sub_eq_add_neg]
      ac_rfl⟩
termination_by b
decreasing_by exact Nat.mod_lt a (Nat.pos_of_ne_zero hb0)

/-- **Theorem 3.12 (`exp96` Coprime CRT Modular Injectivity)**:
    Whenever `Nat.gcd m1 m2 = 1`, the map `x ↦ (x % m1, x % m2)` is injective on `[0, m1 * m2)`. -/
theorem crt_coprime_mod_injective (m1 m2 x y : Nat)
    (hcop : Nat.gcd m1 m2 = 1) (hx : x < m1 * m2) (hy : y < m1 * m2)
    (hm1 : x % m1 = y % m1) (hm2 : x % m2 = y % m2) :
    x = y := by
  have helper : ∀ a b : Nat, a < m1 * m2 → b < m1 * m2 →
      b ≤ a → a % m1 = b % m1 → a % m2 = b % m2 → a = b := by
    intro a b ha hb hle ha1 ha2
    let d : Nat := a - b
    have hd_lt : d < m1 * m2 := by omega
    have hd1 : m1 ∣ d := by
      have hsub : (a - b) % m1 = 0 := by
        have ha_eq := Nat.div_add_mod a m1
        have hb_eq := Nat.div_add_mod b m1
        have hdiv : b / m1 ≤ a / m1 := Nat.div_le_div_right hle
        have hdiff : a - b = m1 * (a / m1 - b / m1) := by
          rw [Nat.mul_sub_left_distrib]
          omega
        rw [hdiff, Nat.mul_mod_right]
      exact Nat.dvd_of_mod_eq_zero hsub
    have hd2 : m2 ∣ d := by
      have hsub : (a - b) % m2 = 0 := by
        have ha_eq := Nat.div_add_mod a m2
        have hb_eq := Nat.div_add_mod b m2
        have hdiv : b / m2 ≤ a / m2 := Nat.div_le_div_right hle
        have hdiff : a - b = m2 * (a / m2 - b / m2) := by
          rw [Nat.mul_sub_left_distrib]
          omega
        rw [hdiff, Nat.mul_mod_right]
      exact Nat.dvd_of_mod_eq_zero hsub
    rcases hd1 with ⟨k1, hk1⟩
    rcases hd2 with ⟨k2, hk2⟩
    rcases natBezout m1 m2 with ⟨⟨u, v⟩, hbez⟩
    rw [hcop] at hbez
    have hmul_dvd : (m1 * m2 : Int) ∣ (d : Int) := by
      refine ⟨u * (k2 : Int) + v * (k1 : Int), ?_⟩
      have hkd1 : (d : Int) = (m1 : Int) * (k1 : Int) := by rw [hk1, Int.natCast_mul]
      have hkd2 : (d : Int) = (m2 : Int) * (k2 : Int) := by rw [hk2, Int.natCast_mul]
      have h1 : u * (m1 : Int) * (d : Int) =
          u * (m1 : Int) * ((m2 : Int) * (k2 : Int)) := by rw [hkd2]
      have h2 : v * (m2 : Int) * (d : Int) =
          v * (m2 : Int) * ((m1 : Int) * (k1 : Int)) := by rw [hkd1]
      calc
        (d : Int) = ((1 : Nat) : Int) * (d : Int) := by simp
        _ = (u * (m1 : Int) + v * (m2 : Int)) * (d : Int) := by rw [← hbez]
        _ = u * (m1 : Int) * (d : Int) + v * (m2 : Int) * (d : Int) := by
            rw [Int.add_mul]
        _ = u * (m1 : Int) * ((m2 : Int) * (k2 : Int)) +
              v * (m2 : Int) * ((m1 : Int) * (k1 : Int)) := by rw [h1, h2]
        _ = ((m1 : Int) * (m2 : Int)) * (u * (k2 : Int) + v * (k1 : Int)) := by
            rw [Int.mul_add]; ac_rfl
    rcases hmul_dvd with ⟨q, hq⟩
    have hq0 : q = 0 := by
      have hpos : (0 : Int) ≤ (d : Int) := Int.natCast_nonneg d
      have hlt' : (d : Int) < ((m1 * m2 : Nat) : Int) := Int.ofNat_lt.mpr hd_lt
      have hcast : ((m1 * m2 : Nat) : Int) = (m1 : Int) * (m2 : Int) := Int.natCast_mul m1 m2
      rw [hq] at hpos hlt'
      have hmm : (0 : Int) ≤ (m1 : Int) * (m2 : Int) :=
        Int.mul_nonneg (Int.natCast_nonneg m1) (Int.natCast_nonneg m2)
      by_cases hq_pos : 1 ≤ q
      · have hle1 : (m1 : Int) * (m2 : Int) * 1 ≤ (m1 : Int) * (m2 : Int) * q :=
          Int.mul_le_mul_of_nonneg_left hq_pos hmm
        omega
      · by_cases hq_neg : q ≤ -1
        · have hle2 : (m1 : Int) * (m2 : Int) * q ≤ (m1 : Int) * (m2 : Int) * (-1) :=
            Int.mul_le_mul_of_nonneg_left hq_neg hmm
          have h0m : (m1 : Int) * (m2 : Int) = 0 ∨ 1 ≤ (m1 : Int) * (m2 : Int) := by omega
          rcases h0m with hzero | hge1
          · rw [hzero] at hlt'; omega
          · omega
        · omega
    have hd0 : d = 0 := by
      rw [hq0, Int.mul_zero] at hq
      exact Int.ofNat.inj hq
    omega
  rcases Nat.le_total y x with hle | hle
  · exact helper x y hx hy hle hm1 hm2
  · exact (helper y x hy hx hle hm1.symm hm2.symm).symm

/-- **Theorem 3.13 (`exp96` Over-Modulated CRT Degree & Cardinality Collapse)**:
    For `n = du + dv` and Farey denominators `dq1, dq2 ≤ n / 2` with `dL + dg = dq1 + dq2`:
    1) `dL ≤ n`,
    2) residual dual-`v` dimension `dL - dv ≤ du`,
    3) for unbalanced splits `2 * du < n`, `dL - dv < dv` (strict compression over direct `v`-sum),
    4) `q ^ (dL - dv) ≤ q ^ du` for all `q ≥ 1`. -/
theorem overmod_crt_degree_collapse (n du dv dq1 dq2 dL dg q : Nat)
    (hn : n = du + dv) (h1 : dq1 ≤ n / 2) (h2 : dq2 ≤ n / 2)
    (hlcm : dL + dg = dq1 + dq2) (hq : 1 ≤ q) :
    dL ≤ n ∧ dL - dv ≤ du ∧ (2 * du < n → dL - dv < dv) ∧ q ^ (dL - dv) ≤ q ^ du := by
  have hdL : dL ≤ n := by omega
  have hdiff : dL - dv ≤ du := by omega
  have hstrict : 2 * du < n → dL - dv < dv := by intro hu; omega
  have hpow : q ^ (dL - dv) ≤ q ^ du := Nat.pow_le_pow_right hq hdiff
  exact ⟨hdL, hdiff, hstrict, hpow⟩

/-- **Theorem 3.14 (`exp96` Dual-`v` CRT Orthogonal Cauchy–Schwarz Compression)**:
    Over any orthogonal dual-`v` index set `R_idx` (`|R_idx| ≤ q ^ du`):
    `normSq (∑_R K_R) ≤ |R_idx| * ∑_R normSq (K_R) ≤ q^{du} * ∑_R normSq (K_R)`. -/
theorem dualv_crt_cauchy_schwarz_collapse {R_idx : Type u} {R : Type v}
    [FinIndex R_idx] [LinearOrderedCommRing R]
    (K : R_idx → ComplexPair R) (q du : Nat) (hcard : FinIndex.card R_idx ≤ q ^ du) :
    ComplexPair.normSq (sumFin K) ≤
        (FinIndex.card R_idx : R) * sumFin (fun r => ComplexPair.normSq (K r)) ∧
      (FinIndex.card R_idx : R) * sumFin (fun r => ComplexPair.normSq (K r)) ≤
        ((q ^ du : Nat) : R) * sumFin (fun r => ComplexPair.normSq (K r)) := by
  have hre : (sumFin (fun r => (K r).re)) ^ 2 ≤
      (FinIndex.card R_idx : R) * sumFin (fun r => ((K r).re) ^ 2) :=
    cauchy_schwarz_sumFin_one (fun r => (K r).re)
  have him : (sumFin (fun r => (K r).im)) ^ 2 ≤
      (FinIndex.card R_idx : R) * sumFin (fun r => ((K r).im) ^ 2) :=
    cauchy_schwarz_sumFin_one (fun r => (K r).im)
  have hcs : ComplexPair.normSq (sumFin K) ≤
      (FinIndex.card R_idx : R) * sumFin (fun r => ComplexPair.normSq (K r)) := by
    unfold ComplexPair.normSq
    rw [ComplexPair.sumFin_re, ComplexPair.sumFin_im]
    have hadd := add_le_add hre him
    have hfac :
        (FinIndex.card R_idx : R) * sumFin (fun r => ((K r).re) ^ 2) +
          (FinIndex.card R_idx : R) * sumFin (fun r => ((K r).im) ^ 2) =
        (FinIndex.card R_idx : R) * sumFin (fun r => ((K r).re) ^ 2 + ((K r).im) ^ 2) := by
      rw [← CommRing.left_distrib, sumFin_add]
    rwa [hfac] at hadd
  have hcast_le : (FinIndex.card R_idx : R) ≤ ((q ^ du : Nat) : R) := by
    have heq : q ^ du = FinIndex.card R_idx + (q ^ du - FinIndex.card R_idx) := by omega
    have hcast_eq : ((q ^ du : Nat) : R) =
        (FinIndex.card R_idx : R) + ((q ^ du - FinIndex.card R_idx : Nat) : R) := by
      rw [← natCast_add, ← heq]
    rw [hcast_eq]
    exact le_add_of_nonneg_right (natCast_nonneg (q ^ du - FinIndex.card R_idx))
  have hsum_nn : 0 ≤ sumFin (fun r => ComplexPair.normSq (K r)) :=
    sumFin_nonneg _ (fun r => ComplexPair.normSq_nonneg (K r))
  exact ⟨hcs, mul_le_mul_of_nonneg_right hcast_le hsum_nn⟩

/-- **Theorem 3.15 (`exp96` Exact Rational Dual-`v` & `M_{div,N}` Step-6 Margin Ledger)**:
    Verifies the `(3,9)` (`1 - 2α = 1/2`), `(4,8)` (`1 - 2α = 1/3`), `Z M_{div,N}` (`3/4 + 1/4 = 1`),
    and Rank-2 prime-divisor singular value conservation identities. -/
theorem exp96_dualv_margin_ledger :
    ((1 - (1 : Rat) / 4) - (1 / 4) = 1 / 2) ∧
    ((1 - (1 : Rat) / 3) - (1 / 3) = 1 / 3) ∧
    ((15 : Rat) / 16 + 1 / 16 = 1) ∧
    ((5 : Rat) / 6 + 1 / 6 = 1) ∧
    ((3 : Rat) / 4 + 1 / 4 = 1) ∧
    ((1 : Rat) - 3 * ((1 : Rat) / 3) = 0) := by
  have hn2 : (2 : Rat) ≠ 0 := rat_nat_ne_zero 2 (by omega)
  have hn3 : (3 : Rat) ≠ 0 := rat_nat_ne_zero 3 (by omega)
  have hn4 : (4 : Rat) ≠ 0 := rat_nat_ne_zero 4 (by omega)
  have hn6 : (6 : Rat) ≠ 0 := rat_nat_ne_zero 6 (by omega)
  have hn16 : (16 : Rat) ≠ 0 := rat_nat_ne_zero 16 (by omega)
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · apply rat_mul_right_cancel hn4
    rw [sub_mul, sub_mul, CommRing.one_mul, rat_div_cancel_mul 1 4 hn4]
    have h4 : (4 : Rat) = 2 * 2 := (rat_cast_mul 2 2 4 rfl).symm
    have hR : (1 / 2 : Rat) * 4 = (1 / 2 : Rat) * 2 * 2 := by
      rw [h4, ← CommRing.mul_assoc]
    rw [hR, rat_div_cancel_mul 1 2 hn2, CommRing.one_mul]
    apply add_left_cancel (a := (1 : Rat) + 1)
    rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg]
    have hre : (1 : Rat) + 1 + ((4 : Rat) + -(1) + -(1)) = 4 + ((-(1) + 1) + ((-(1) + 1))) := by ac_rfl
    rw [hre, CommRing.add_left_neg, add_zero, add_zero]
    rw [show (1 : Rat) + 1 + 2 = 2 + 2 from by rw [show (1 : Rat) + 1 = 2 from rat_cast_add 1 1 2 rfl]]
    exact (rat_cast_add 2 2 4 rfl).symm
  · apply rat_mul_right_cancel hn3
    rw [sub_mul, sub_mul, CommRing.one_mul, rat_div_cancel_mul 1 3 hn3]
    apply add_left_cancel (a := (1 : Rat) + 1)
    rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg]
    have hre : (1 : Rat) + 1 + ((3 : Rat) + -(1) + -(1)) = 3 + ((-(1) + 1) + (-(1) + 1)) := by ac_rfl
    rw [hre, CommRing.add_left_neg, add_zero, add_zero]
    rw [show (1 : Rat) + 1 = 2 from rat_cast_add 1 1 2 rfl]
    exact (rat_cast_add 2 1 3 rfl).symm
  · apply rat_mul_right_cancel hn16
    rw [right_distrib, rat_div_cancel_mul 15 16 hn16, rat_div_cancel_mul 1 16 hn16,
      CommRing.one_mul]
    exact rat_cast_add 15 1 16 rfl
  · apply rat_mul_right_cancel hn6
    rw [right_distrib, rat_div_cancel_mul 5 6 hn6, rat_div_cancel_mul 1 6 hn6,
      CommRing.one_mul]
    exact rat_cast_add 5 1 6 rfl
  · apply rat_mul_right_cancel hn4
    rw [right_distrib, rat_div_cancel_mul 3 4 hn4, rat_div_cancel_mul 1 4 hn4,
      CommRing.one_mul]
    exact rat_cast_add 3 1 4 rfl
  · apply rat_mul_right_cancel hn3
    rw [sub_mul, CommRing.one_mul, zero_mul, CommRing.mul_assoc,
      rat_div_cancel_mul 1 3 hn3, mul_one, sub_self]

end DualVCrt

end OddQAndZAnalyticBridgesCert

/-! ### Axiom Audits (`propext`, `Classical.choice`, `Quot.sound` only, zero `sorry`) -/

-- Section 1: Graded Convolution & Flat-Top Plateau Heath-Brown R_tail == 0
#print axioms OddQAndZAnalyticBridgesCert.hb_identity_commRing
#print axioms OddQAndZAnalyticBridgesCert.hb_identity_K2
#print axioms OddQAndZAnalyticBridgesCert.hb_identity_K3
#print axioms OddQAndZAnalyticBridgesCert.hb_identity_K4
#print axioms OddQAndZAnalyticBridgesCert.hb_identity_K5
#print axioms OddQAndZAnalyticBridgesCert.aconv_comm
#print axioms OddQAndZAnalyticBridgesCert.aconv_assoc
#print axioms OddQAndZAnalyticBridgesCert.aconv_eps_left
#print axioms OddQAndZAnalyticBridgesCert.aconv_eps_right
#print axioms OddQAndZAnalyticBridgesCert.aconv_heath_brown_identity
#print axioms OddQAndZAnalyticBridgesCert.aconv_plateau_E_vanishes
#print axioms OddQAndZAnalyticBridgesCert.aconv_apow_eq_zero_of_plateau
#print axioms OddQAndZAnalyticBridgesCert.aconv_Rtail_eq_zero_of_plateau
#print axioms OddQAndZAnalyticBridgesCert.aconv_Rtail_eq_zero_of_plateau_le
#print axioms OddQAndZAnalyticBridgesCert.aconv_flattop_Rtail_zero_at_floor
#print axioms OddQAndZAnalyticBridgesCert.dconv_eq_div_sum
#print axioms OddQAndZAnalyticBridgesCert.dconv_comm
#print axioms OddQAndZAnalyticBridgesCert.dconv_assoc
#print axioms OddQAndZAnalyticBridgesCert.dconv_deps_left
#print axioms OddQAndZAnalyticBridgesCert.dconv_deps_right
#print axioms OddQAndZAnalyticBridgesCert.dconv_heath_brown_identity
#print axioms OddQAndZAnalyticBridgesCert.dconv_plateau_E_vanishes
#print axioms OddQAndZAnalyticBridgesCert.dconv_dpow_eq_zero_of_plateau
#print axioms OddQAndZAnalyticBridgesCert.dconv_Rtail_eq_zero_of_plateau

-- Section 2: 8-Point Wick Diagonal/Off-Diagonal Identity & CS_L4 Wiener-L1 Bound
#print axioms OddQAndZAnalyticBridgesCert.parseval_second_moment
#print axioms OddQAndZAnalyticBridgesCert.parseval_fourth_moment_4cycle
#print axioms OddQAndZAnalyticBridgesCert.eight_point_conv_to_4cycle
#print axioms OddQAndZAnalyticBridgesCert.four_cycle_wick_off_split
#print axioms OddQAndZAnalyticBridgesCert.wick_three_pairing_inclusion_exclusion
#print axioms OddQAndZAnalyticBridgesCert.wick_odd_order_formula
#print axioms OddQAndZAnalyticBridgesCert.wick_zmod_even_formula
#print axioms OddQAndZAnalyticBridgesCert.wick_conj_symm_real
#print axioms OddQAndZAnalyticBridgesCert.wick_lower_and_upper_sandwich
#print axioms OddQAndZAnalyticBridgesCert.wiener_L1_sq_le_card_mul_L2
#print axioms OddQAndZAnalyticBridgesCert.wiener_L1_fourth_le_card_sq_mul_L2_sq
#print axioms OddQAndZAnalyticBridgesCert.cs_L4_sq_bound
#print axioms OddQAndZAnalyticBridgesCert.cs_L4_kurtosis_monotonicity
#print axioms OddQAndZAnalyticBridgesCert.cs_L4_lt_one_of_moment_bound
#print axioms OddQAndZAnalyticBridgesCert.step6_cs_exp_neg_iff
#print axioms OddQAndZAnalyticBridgesCert.step6_exp85_exp98_ledger_rows

-- Section 3: D_{B2} Non-Collision Welch-Floor & Dual-v CRT Orthogonal Decomposition
#print axioms OddQAndZAnalyticBridgesCert.sidon_injective
#print axioms OddQAndZAnalyticBridgesCert.sidon_eq_iff
#print axioms OddQAndZAnalyticBridgesCert.sidon_additive_energy_add_eq
#print axioms OddQAndZAnalyticBridgesCert.sidon_additive_energy_exact
#print axioms OddQAndZAnalyticBridgesCert.sidon_additive_energy_ring
#print axioms OddQAndZAnalyticBridgesCert.sidon_diff_energy_exact
#print axioms OddQAndZAnalyticBridgesCert.sidon_fourier_parseval_second
#print axioms OddQAndZAnalyticBridgesCert.sidon_fourier_parseval_fourth_moment
#print axioms OddQAndZAnalyticBridgesCert.sidon_nonzero_fourth_moment
#print axioms OddQAndZAnalyticBridgesCert.db2_flat_spectrum_N_sq_identities
#print axioms OddQAndZAnalyticBridgesCert.welch_floor_bound
#print axioms OddQAndZAnalyticBridgesCert.welch_floor_rat_M_sq
#print axioms OddQAndZAnalyticBridgesCert.eisenstein_fin3_ortho
#print axioms OddQAndZAnalyticBridgesCert.singerFin7_isSidon
#print axioms OddQAndZAnalyticBridgesCert.singerFin7_energy_15
#print axioms OddQAndZAnalyticBridgesCert.db2F3K1_isSidon
#print axioms OddQAndZAnalyticBridgesCert.db2F3K1_energy_15
#print axioms OddQAndZAnalyticBridgesCert.dualv_parseval_conservation
#print axioms OddQAndZAnalyticBridgesCert.crt_coprime_mod_injective
#print axioms OddQAndZAnalyticBridgesCert.overmod_crt_degree_collapse
#print axioms OddQAndZAnalyticBridgesCert.dualv_crt_cauchy_schwarz_collapse
#print axioms OddQAndZAnalyticBridgesCert.exp96_dualv_margin_ledger

