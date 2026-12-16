/-
  OddQChar3DiagAndLatticeCert.lean — Standalone Lean 4.36.0 Certificate
  Author: nap

  Pure-Lean algebraic and inequality certificate covering Wave 8 Char-3 advances
  (exp25, exp30, exp31, exp36):
    1. Char-3 Frobenius Cube-Root Lattice Uniqueness (exp31):
       Over any cube-reduced commutative ring `R` of characteristic 3 (`3 = 0`):
       `(a - b)^3 = a^3 - b^3`, cube injectivity `a^3 = b^3 ↔ a = b`, unique cube roots,
       and `α^3 = t → (a1^3 = t * a2^3 ↔ a1 = α * a2)`, plus the squarefree-ideal
       divisibility equivalence `D1 ∣ (t * a2^3 - a1^3) ↔ D1 ∣ (a1 - α * a2)` and `Fin 3` witness.
    2. Char-3 Cross-Modulus Shared-Factor Divisibility Identities (exp25 & exp30):
       Over any commutative ring `R` with `(3 : R) = 0`:
       - (exp25) `(a1^3 - t * a2^3) * a2'^3 - (a1'^3 - t * a2'^3) * a2^3 = (a1 * a2' - a1' * a2)^3`,
         implying cube-radical shared factors `d` satisfy `d ∣ (a1 * a2' - a1' * a2)` and `deg d ≤ 2 * m`.
       - (exp30) `(t * a2^3 - a1^3) - (t * a2'^3 - a1^3) = t * (a2 - a2')^3`,
         implying cube-radical shared factors `d` satisfy `d ∣ t * (a2 - a2')` and `deg d ≤ m`
         when `a2, a2'` are monic of degree `m` and `deg t ≤ 1`.
    3. `exp30` `k = 1` Diagonal Half-Closure Bound Framework (`D4` + `I_off`):
       Over any linearly ordered commutative ring `R` (`Int`, `Rat`) and `Nat` (`Fin` finite sums):
       - Exact `Diag + I_off` decomposition of `||∑_i T_i||_F^2`,
       - Exact `v = 0` / `v ≠ 0` split `Diag = Diag_0 + Diag_nz`,
       - `k1_half_closure_bound` and end-to-end `k = 1` Cauchy–Schwarz + `D4` closure bounds.
    4. Char-3 Exact Legendre Identity on `Fin 3` (exp36):
       Explicit `chi3 : Fin 3 → Int` (`0 ↦ 0, 1 ↦ 1, 2 ↦ -1`), congruence
       `3 ∣ (chi3 x - x.val)` (and `chi3 x % 3 = x.val`), exact multiplicativity
       `chi3 (x * y) = chi3 x * chi3 y`, and the lossless `exp36` Pellet–Stickelberger
       `μ ≡ (-1)^n * Disc (mod 3)` characterization over `{-1, 0, 1}`.

  Zero Mathlib imports; pure Lean 4.36.0 core only.
-/

namespace OddQChar3DiagAndLatticeCert

/-! ### Section 0: Self-Contained Ring, Order, Divisibility, & Finite-Sum Infrastructure -/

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

/-- Low-priority `OfNat` bridge for numerals `≥ 2` on any `NatCast` ring. -/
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

theorem eq_of_sub_eq_zero {a b : R} (h : a - b = 0) : a = b := by
  have h1 := congrArg (· + b) h
  rw [sub_add_cancel, CommRing.zero_add] at h1
  exact h1

theorem sub_eq_zero_of_eq {a b : R} (h : a = b) : a - b = 0 := by
  rw [h, sub_self]

theorem pow_one (a : R) : a ^ 1 = a := by
  rw [CommRing.pow_succ a 0, CommRing.pow_zero, CommRing.one_mul]

theorem pow_two (a : R) : a ^ 2 = a * a := by
  rw [CommRing.pow_succ a 1, pow_one]

theorem pow_three (a : R) : a ^ 3 = a * a * a := by
  rw [CommRing.pow_succ a 2, pow_two]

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

theorem natCast_one : (Nat.cast 1 : R) = 1 := by
  rw [CommRing.natCast_succ, CommRing.natCast_zero, CommRing.zero_add]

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

instance : NatCast (Fin 3) := ⟨Fin.ofNat 3⟩

instance : CommRing (Fin 3) where
  add_assoc := by decide
  add_comm := by decide
  zero_add := by decide
  add_left_neg := by decide
  sub_eq_add_neg := by decide
  mul_assoc := by decide
  mul_comm := by decide
  one_mul := by decide
  left_distrib := by decide
  natCast_zero := rfl
  natCast_succ n := by
    change Fin.ofNat 3 (n + 1) = Fin.ofNat 3 n + 1
    apply Fin.ext
    change (n + 1) % 3 = ((n % 3) + (1 % 3)) % 3
    omega
  pow_zero := Fin.pow_zero
  pow_succ := Fin.pow_succ

/-- Ring divisibility predicate in any `CommRing R` (`d ∣_R x`). -/
def ringDvd {R : Type u} [CommRing R] (d x : R) : Prop :=
  ∃ q : R, x = d * q

theorem ringDvd_refl {R : Type u} [CommRing R] (x : R) : ringDvd x x :=
  ⟨1, (mul_one x).symm⟩

theorem ringDvd_trans {R : Type u} [CommRing R] {a b c : R}
    (hab : ringDvd a b) (hbc : ringDvd b c) : ringDvd a c := by
  rcases hab with ⟨q1, rfl⟩
  rcases hbc with ⟨q2, rfl⟩
  exact ⟨q1 * q2, CommRing.mul_assoc a q1 q2⟩

theorem ringDvd_mul_right {R : Type u} [CommRing R] {d a : R} (h : ringDvd d a) (b : R) :
    ringDvd d (a * b) := by
  rcases h with ⟨q, rfl⟩
  exact ⟨q * b, CommRing.mul_assoc d q b⟩

theorem ringDvd_mul_left {R : Type u} [CommRing R] {d b : R} (a : R) (h : ringDvd d b) :
    ringDvd d (a * b) := by
  rw [CommRing.mul_comm]
  exact ringDvd_mul_right h a

theorem ringDvd_neg {R : Type u} [CommRing R] {d a : R} (h : ringDvd d a) : ringDvd d (-a) := by
  rcases h with ⟨q, rfl⟩
  exact ⟨-q, (mul_neg d q).symm⟩

theorem ringDvd_add {R : Type u} [CommRing R] {d a b : R}
    (ha : ringDvd d a) (hb : ringDvd d b) : ringDvd d (a + b) := by
  rcases ha with ⟨q1, rfl⟩
  rcases hb with ⟨q2, rfl⟩
  exact ⟨q1 + q2, (CommRing.left_distrib d q1 q2).symm⟩

theorem ringDvd_sub {R : Type u} [CommRing R] {d a b : R}
    (ha : ringDvd d a) (hb : ringDvd d b) : ringDvd d (a - b) := by
  rw [CommRing.sub_eq_add_neg]
  exact ringDvd_add ha (ringDvd_neg hb)

theorem ringDvd_cube {R : Type u} [CommRing R] {d a : R} (h : ringDvd d a) :
    ringDvd d (a ^ 3) := by
  rw [pow_three]
  exact ringDvd_mul_left (a * a) h

/-- Abstract polynomial-like degree bound axioms on a commutative ring (`deg(0) = 0`). -/
class DegreeBound (R : Type u) [CommRing R] where
  deg : R → Nat
  deg_sub_le : ∀ a b : R, deg (a - b) ≤ max (deg a) (deg b)
  deg_mul_le : ∀ a b : R, deg (a * b) ≤ deg a + deg b
  deg_le_of_dvd : ∀ {d x : R}, ringDvd d x → x ≠ 0 → deg d ≤ deg x

/-- Explicit finite enumeration of a finite index type `α`. -/
class FinIndex (α : Type u) where
  elems : List α
  mem_elems : ∀ x : α, x ∈ elems

/-- Cardinality of a finite index type. -/
def FinIndex.card (α : Type u) [inst : FinIndex α] : Nat :=
  inst.elems.length

instance (n : Nat) : FinIndex (Fin n) where
  elems := List.finRange n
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

/-- Finite product over an arbitrary list of elements. -/
def prodList {α : Type u} {R : Type v} [Mul R] [One R] (xs : List α) (f : α → R) : R :=
  match xs with
  | [] => 1
  | a :: as => f a * prodList as f

/-- Ordered strict-pair sum `∑_{a < b in xs} g a b`. -/
def sumStrictPairs {α : Type u} {R : Type v} [Add R] [Zero R]
    (xs : List α) (g : α → α → R) : R :=
  match xs with
  | [] => 0
  | a :: as => sumList as (fun b => g a b) + sumStrictPairs as g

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

theorem sumList_diag_add_off {α : Type u} {R : Type v} [DecidableEq α] [CommRing R]
    (xs : List α) (hnd : xs.Nodup) (g : α → α → R) :
    sumList xs (fun i => sumList xs (fun j => g i j)) =
      sumList xs (fun i => g i i) +
        sumList xs (fun i => sumList xs (fun j => if i = j then 0 else g i j)) := by
  have hrow :
      sumList xs (fun i => sumList xs (fun j => g i j)) =
        sumList xs (fun i => g i i + sumList xs (fun j => if i = j then 0 else g i j)) := by
    apply sumList_congr
    intro i hi
    have hsp := sumList_split_elem xs hnd hi (fun j => g i j)
    rw [hsp]
    congr 1
    apply sumList_congr
    intro j _
    by_cases hij : i = j
    · subst hij; simp
    · have hji : j ≠ i := fun h => hij h.symm
      simp [hij, hji]
  rw [hrow, sumList_add]

theorem sumList_diag_add_two_strict {α : Type u} {R : Type v} [CommRing R]
    (xs : List α) (g : α → α → R) (hsym : ∀ x y, g x y = g y x) :
    sumList xs (fun i => sumList xs (fun j => g i j)) =
      sumList xs (fun i => g i i) + (2 : R) * sumStrictPairs xs g := by
  induction xs with
  | nil =>
    change 0 = 0 + (2 : R) * 0
    rw [mul_zero, add_zero]
  | cons a as ih =>
    change (g a a + sumList as (fun j => g a j)) +
        sumList as (fun i => g i a + sumList as (fun j => g i j)) =
      (g a a + sumList as (fun i => g i i)) +
        (2 : R) * (sumList as (fun b => g a b) + sumStrictPairs as g)
    have hsym' : sumList as (fun x => g x a) = sumList as (fun j => g a j) :=
      sumList_congr (fun x _ => hsym x a)
    rw [sumList_add, hsym', ih,
      CommRing.left_distrib, two_mul (sumList as (fun b => g a b))]
    ac_rfl

theorem sumStrictPairs_mul_left {α : Type u} {R : Type v} [CommRing R]
    (xs : List α) (c : R) (g : α → α → R) :
    sumStrictPairs xs (fun i j => c * g i j) = c * sumStrictPairs xs g := by
  induction xs with
  | nil =>
    change 0 = c * 0
    rw [mul_zero]
  | cons a as ih =>
    change sumList as (fun b => c * g a b) + sumStrictPairs as (fun i j => c * g i j) =
      c * (sumList as (fun b => g a b) + sumStrictPairs as g)
    rw [sumList_mul_left, ih, CommRing.left_distrib]

theorem sumStrictPairs_congr {α : Type u} {R : Type v} [CommRing R]
    (xs : List α) (g1 g2 : α → α → R) (h : ∀ x y, g1 x y = g2 x y) :
    sumStrictPairs xs g1 = sumStrictPairs xs g2 := by
  induction xs with
  | nil => rfl
  | cons a as ih =>
    change sumList as (fun b => g1 a b) + sumStrictPairs as g1 =
      sumList as (fun b => g2 a b) + sumStrictPairs as g2
    rw [sumList_congr (fun b _ => h a b), ih]

theorem sumStrictPairs_add {α : Type u} {R : Type v} [CommRing R]
    (xs : List α) (g1 g2 : α → α → R) :
    sumStrictPairs xs (fun i j => g1 i j + g2 i j) =
      sumStrictPairs xs g1 + sumStrictPairs xs g2 := by
  induction xs with
  | nil =>
    change 0 = 0 + 0
    rw [add_zero]
  | cons a as ih =>
    change sumList as (fun b => g1 a b + g2 a b) + sumStrictPairs as (fun i j => g1 i j + g2 i j) =
      (sumList as (fun b => g1 a b) + sumStrictPairs as g1) +
        (sumList as (fun b => g2 a b) + sumStrictPairs as g2)
    rw [sumList_add, ih]
    ac_rfl

theorem sumList_sumStrictPairs {α : Type u} {β : Type v} {R : Type w} [CommRing R]
    (ys : List β) (xs : List α) (g : β → α → α → R) :
    sumList ys (fun k => sumStrictPairs xs (fun i j => g k i j)) =
      sumStrictPairs xs (fun i j => sumList ys (fun k => g k i j)) := by
  induction ys with
  | nil =>
    have h0 : ∀ zs : List α, sumStrictPairs zs (fun _ _ => (0 : R)) = 0 := fun zs => by
      induction zs with
      | nil => rfl
      | cons _ as ihz =>
        change sumList as (fun _ => (0 : R)) + sumStrictPairs as (fun _ _ => (0 : R)) = 0
        rw [sumList_zero, ihz, add_zero]
    change 0 = sumStrictPairs xs (fun _ _ => (0 : R))
    exact (h0 xs).symm
  | cons y ys ihy =>
    simp only [sumList_cons, ihy, sumStrictPairs_add]

end SumListLemmas

section NatSumHelpers

theorem sumListNat_congr {α : Type u} {xs : List α} {f g : α → Nat}
    (h : ∀ x ∈ xs, f x = g x) : sumList xs f = sumList xs g := by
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

theorem sumListNat_mul_left {α : Type u} (xs : List α) (c : Nat) (f : α → Nat) :
    sumList xs (fun x => c * f x) = c * sumList xs f := by
  induction xs with
  | nil => simp [sumList_nil]
  | cons a as ih => simp [sumList_cons, ih, Nat.mul_add]

theorem sumListNat_mul_right {α : Type u} (xs : List α) (f : α → Nat) (c : Nat) :
    sumList xs (fun x => f x * c) = sumList xs f * c := by
  induction xs with
  | nil => simp [sumList_nil]
  | cons a as ih => simp [sumList_cons, ih, Nat.add_mul]

theorem sumListNat_comm {α : Type u} {β : Type v} (xs : List α) (ys : List β) (f : α → β → Nat) :
    sumList xs (fun x => sumList ys (fun y => f x y)) =
      sumList ys (fun y => sumList xs (fun x => f x y)) := by
  induction xs with
  | nil =>
    have h0 : ∀ zs : List β, sumList zs (fun _ => 0) = 0 := fun zs => by
      induction zs with
      | nil => rfl
      | cons _ _ ihz => simp [sumList_cons, ihz]
    change 0 = sumList ys (fun _ => 0)
    exact (h0 ys).symm
  | cons a as ih =>
    simp only [sumList_cons, ih]
    symm
    exact sumListNat_add ys (fun y => f a y) (fun y => sumList as (fun x => f x y))

theorem sumListNat_split_elem {α : Type u} [DecidableEq α]
    (xs : List α) (hnd : xs.Nodup) {v0 : α} (hv0 : v0 ∈ xs) (f : α → Nat) :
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
        apply sumListNat_congr
        intro v hv
        have hne : v ≠ v0 := fun h => ha_nmem (h ▸ hv)
        simp [hne]
      change f v0 + sumList as f =
        f v0 + ((if v0 = v0 then 0 else f v0) + sumList as (fun v => if v = v0 then 0 else f v))
      simp [hrest]
    | tail _ hmem =>
      have hne : a ≠ v0 := fun h => ha_nmem (h ▸ hmem)
      have hih := ih has_nd hmem
      change f a + sumList as f =
        f v0 + ((if a = v0 then 0 else f a) + sumList as (fun v => if v = v0 then 0 else f v))
      simp [hne]
      omega

theorem sumListNat_diag_add_off {α : Type u} [DecidableEq α]
    (xs : List α) (hnd : xs.Nodup) (g : α → α → Nat) :
    sumList xs (fun i => sumList xs (fun j => g i j)) =
      sumList xs (fun i => g i i) +
        sumList xs (fun i => sumList xs (fun j => if i = j then 0 else g i j)) := by
  have hrow :
      sumList xs (fun i => sumList xs (fun j => g i j)) =
        sumList xs (fun i => g i i + sumList xs (fun j => if i = j then 0 else g i j)) := by
    apply sumListNat_congr
    intro i hi
    have hsp := sumListNat_split_elem xs hnd hi (fun j => g i j)
    rw [hsp]
    congr 1
    apply sumListNat_congr
    intro j _
    by_cases hij : i = j
    · subst hij; simp
    · have hji : j ≠ i := fun h => hij h.symm
      simp [hij, hji]
  rw [hrow, sumListNat_add]

theorem sumListNat_le_sumListNat {α : Type u} (xs : List α) (f g : α → Nat)
    (h : ∀ x ∈ xs, f x ≤ g x) : sumList xs f ≤ sumList xs g := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons a as ih =>
    have ha : f a ≤ g a := h a (List.Mem.head as)
    have has : sumList as f ≤ sumList as g := ih (fun x hx => h x (List.Mem.tail a hx))
    change f a + sumList as f ≤ g a + sumList as g
    exact Nat.add_le_add ha has

end NatSumHelpers

/-! ### Section 1: Char-3 Frobenius Cube-Root Lattice Uniqueness (`exp31`) -/

private theorem add_sq_eq {R : Type u} [CommRing R] (u v : R) :
    (u + v) ^ 2 = (u ^ 2 + v ^ 2) + (2 : R) * (u * v) := by
  calc
    (u + v) ^ 2 = (u + v) * (u + v) := pow_two (u + v)
    _ = u * (u + v) + v * (u + v) := right_distrib u v (u + v)
    _ = (u * u + u * v) + (v * u + v * v) := by rw [CommRing.left_distrib, CommRing.left_distrib]
    _ = (u * u + v * v) + (u * v + u * v) := by
        rw [CommRing.mul_comm v u]
        ac_rfl
    _ = (u ^ 2 + v ^ 2) + (2 : R) * (u * v) := by
        rw [pow_two u, pow_two v, two_mul (u * v)]

/-- Exact commutative-ring binomial cube expansion: `(a + b)^3 = a^3 + b^3 + 3 * (a * b * (a + b))`. -/
theorem cube_add_eq {R : Type u} [CommRing R] (a b : R) :
    (a + b) ^ 3 = a ^ 3 + b ^ 3 + (3 : R) * (a * b * (a + b)) := by
  calc
    (a + b) ^ 3 = (a + b) * ((a + b) * (a + b)) := by
      rw [pow_three, CommRing.mul_assoc]
    _ = (a + b) * (a * a + b * b + (a * b + a * b)) := by
        rw [← pow_two (a + b), add_sq_eq, pow_two, pow_two, two_mul]
    _ = (a * a * a + a * (b * b) + a * (a * b + a * b)) +
        (b * (a * a) + b * b * b + b * (a * b + a * b)) := by
        rw [right_distrib]
        congr 1 <;> rw [CommRing.left_distrib, CommRing.left_distrib, CommRing.mul_assoc]
    _ = (a ^ 3 + b ^ 3) +
        ((a * b * (a + b)) + (a * b * (a + b)) + (a * b * (a + b))) := by
        rw [pow_three a, pow_three b, CommRing.left_distrib (a * b) a b]
        rw [CommRing.left_distrib a (a * b) (a * b), CommRing.left_distrib b (a * b) (a * b)]
        ac_rfl
    _ = a ^ 3 + b ^ 3 + (3 : R) * (a * b * (a + b)) := by
        rw [three_mul]

/-- Char-3 Frobenius additivity: `(a + b)^3 = a^3 + b^3`. -/
theorem char3_frobenius_add {R : Type u} [CommRing R] (h3 : (3 : R) = 0) (a b : R) :
    (a + b) ^ 3 = a ^ 3 + b ^ 3 := by
  rw [cube_add_eq, h3, zero_mul, add_zero]

/-- Char-3 Frobenius subtraction linearity: `(a - b)^3 = a^3 - b^3`. -/
theorem char3_frobenius_sub {R : Type u} [CommRing R] (h3 : (3 : R) = 0) (a b : R) :
    (a - b) ^ 3 = a ^ 3 - b ^ 3 := by
  have hneg : (-b) ^ 3 = -(b ^ (3 : Nat)) := by
    rw [pow_three (-b), pow_three b, neg_mul_neg, mul_neg]
  rw [CommRing.sub_eq_add_neg, char3_frobenius_add h3, hneg, ← CommRing.sub_eq_add_neg]

/-- Frobenius cube injectivity over any cube-reduced Char-3 ring: `a^3 = b^3 ↔ a = b`. -/
theorem char3_cube_eq_iff_eq {R : Type u} [CommRing R] (h3 : (3 : R) = 0)
    (hred : ∀ x : R, x ^ 3 = 0 → x = 0) (a b : R) :
    a ^ 3 = b ^ 3 ↔ a = b := by
  constructor
  · intro h
    have hdiff : (a - b) ^ 3 = 0 := by
      rw [char3_frobenius_sub h3, h, sub_self]
    exact eq_of_sub_eq_zero (hred (a - b) hdiff)
  · intro h
    rw [h]

/-- Uniqueness of cube roots over any cube-reduced Char-3 ring. -/
theorem char3_cube_root_unique {R : Type u} [CommRing R] (h3 : (3 : R) = 0)
    (hred : ∀ x : R, x ^ 3 = 0 → x = 0) {α1 α2 t : R}
    (h1 : α1 ^ 3 = t) (h2 : α2 ^ 3 = t) : α1 = α2 :=
  (char3_cube_eq_iff_eq h3 hred α1 α2).mp (h1.trans h2.symm)

/-- Theorem 1a (`exp31` Char-3 Frobenius Cube-Root Lattice Uniqueness):
    In any Char-3 cube-reduced ring `R`, if `α^3 = t`, then
    `a1^3 = t * a2^3 ↔ a1 = α * a2`. -/
theorem char3_cube_root_lattice_equiv {R : Type u} [CommRing R] (h3 : (3 : R) = 0)
    (hred : ∀ x : R, x ^ 3 = 0 → x = 0) {α t : R} (hα : α ^ 3 = t) (a1 a2 : R) :
    a1 ^ 3 = t * a2 ^ 3 ↔ a1 = α * a2 := by
  have ht : t * a2 ^ 3 = (α * a2) ^ 3 := by
    rw [mul_pow, hα]
  rw [ht]
  exact char3_cube_eq_iff_eq h3 hred a1 (α * a2)

/-- Difference form of `char3_cube_root_lattice_equiv`: `t * a2^3 - a1^3 = 0 ↔ a1 - α * a2 = 0`. -/
theorem char3_cube_root_lattice_sub_equiv {R : Type u} [CommRing R] (h3 : (3 : R) = 0)
    (hred : ∀ x : R, x ^ 3 = 0 → x = 0) {α t : R} (hα : α ^ 3 = t) (a1 a2 : R) :
    t * a2 ^ 3 - a1 ^ 3 = 0 ↔ a1 - α * a2 = 0 := by
  constructor
  · intro h
    have heq : a1 ^ 3 = t * a2 ^ 3 := (eq_of_sub_eq_zero h).symm
    exact sub_eq_zero_of_eq ((char3_cube_root_lattice_equiv h3 hred hα a1 a2).mp heq)
  · intro h
    have heq : a1 = α * a2 := eq_of_sub_eq_zero h
    exact sub_eq_zero_of_eq ((char3_cube_root_lattice_equiv h3 hred hα a1 a2).mpr heq).symm

/-- Theorem 1b (`exp31` Squarefree-Ideal Lattice Kernel `D1 ∣ (T A2^3 - A1^3) ↔ D1 ∣ (A1 - α A2)`):
    Over any Char-3 ring `R`, if a divisor `D1` is cube-radical (`∀ z, D1 ∣ z^3 → D1 ∣ z`)
    and `D1 ∣ (α^3 - t)`, then `D1 ∣ (t * a2^3 - a1^3) ↔ D1 ∣ (a1 - α * a2)`. -/
theorem char3_squarefree_dvd_lattice_equiv {R : Type u} [CommRing R] (h3 : (3 : R) = 0)
    (D1 α t a1 a2 : R)
    (hrad : ∀ z : R, ringDvd D1 (z ^ 3) → ringDvd D1 z)
    (hα : ringDvd D1 (α ^ 3 - t)) :
    ringDvd D1 (t * a2 ^ 3 - a1 ^ 3) ↔ ringDvd D1 (a1 - α * a2) := by
  have hid1 : (a1 - α * a2) ^ 3 = -(t * a2 ^ 3 - a1 ^ 3) - (α ^ 3 - t) * a2 ^ 3 := by
    rw [char3_frobenius_sub h3, mul_pow, neg_sub, sub_mul]
    simp only [CommRing.sub_eq_add_neg, neg_add, neg_neg]
    have hre :
        (a1 ^ 3 + -(t * a2 ^ 3)) + (-(α ^ 3 * a2 ^ 3) + t * a2 ^ 3) =
          (a1 ^ 3 + -(α ^ 3 * a2 ^ 3)) + (t * a2 ^ 3 + -(t * a2 ^ 3)) := by ac_rfl
    rw [hre, add_right_neg, add_zero, CommRing.add_comm]
  have hid2 : t * a2 ^ 3 - a1 ^ 3 = -((α ^ 3 - t) * a2 ^ 3 + (a1 - α * a2) ^ 3) := by
    rw [char3_frobenius_sub h3, mul_pow, sub_mul]
    simp only [CommRing.sub_eq_add_neg, neg_add, neg_neg]
    have hre :
        (-(α ^ 3 * a2 ^ 3) + t * a2 ^ 3) + (-a1 ^ 3 + α ^ 3 * a2 ^ 3) =
          (-a1 ^ 3 + t * a2 ^ 3) + (α ^ 3 * a2 ^ 3 + -(α ^ 3 * a2 ^ 3)) := by ac_rfl
    rw [hre, add_right_neg, add_zero, CommRing.add_comm]
  constructor
  · intro hG
    apply hrad
    rw [hid1]
    exact ringDvd_sub (ringDvd_neg hG) (ringDvd_mul_right hα (a2 ^ 3))
  · intro hL
    rw [hid2]
    exact ringDvd_neg (ringDvd_add (ringDvd_mul_right hα (a2 ^ 3)) (ringDvd_cube hL))

/-- Non-vacuous witness: `Fin 3` is cube-reduced of characteristic 3 (`a1^3 = t * a2^3 ↔ a1 = t * a2`). -/
theorem fin3_char_three : (3 : Fin 3) = 0 := rfl

theorem fin3_cube_reduced : ∀ x : Fin 3, x ^ 3 = 0 → x = 0 := by
  decide

theorem fin3_cube_self : ∀ x : Fin 3, x ^ 3 = x := by
  decide

theorem fin3_cube_root_lattice_equiv (t a1 a2 : Fin 3) :
    a1 ^ 3 = t * a2 ^ 3 ↔ a1 = t * a2 :=
  char3_cube_root_lattice_equiv fin3_char_three fin3_cube_reduced (fin3_cube_self t) a1 a2

/-! ### Section 2: Char-3 Cross-Modulus Shared-Factor Divisibility Identities (`exp25` & `exp30`) -/

/-- Theorem 2a (`exp25` Cross-Modulus Eliminant Identity):
    Over any Char-3 commutative ring `R`,
    `(a1^3 - t * a2^3) * a2'^3 - (a1'^3 - t * a2'^3) * a2^3 = (a1 * a2' - a1' * a2)^3`. -/
theorem char3_cross_modulus_eliminant_sub {R : Type u} [CommRing R] (h3 : (3 : R) = 0)
    (t a1 a2 a1' a2' : R) :
    (a1 ^ 3 - t * a2 ^ 3) * a2' ^ 3 - (a1' ^ 3 - t * a2' ^ 3) * a2 ^ 3 =
      (a1 * a2' - a1' * a2) ^ 3 := by
  rw [char3_frobenius_sub h3, mul_pow, mul_pow]
  rw [sub_mul, sub_mul]
  have hcancel : (t * a2 ^ 3) * a2' ^ 3 = (t * a2' ^ 3) * a2 ^ 3 := by ac_rfl
  rw [hcancel]
  simp only [CommRing.sub_eq_add_neg, neg_add, neg_neg]
  have hre :
      (a1 ^ 3 * a2' ^ 3 + -((t * a2' ^ 3) * a2 ^ 3)) +
          (-(a1' ^ 3 * a2 ^ 3) + (t * a2' ^ 3) * a2 ^ 3) =
        (a1 ^ 3 * a2' ^ 3 + -(a1' ^ 3 * a2 ^ 3)) +
          (-((t * a2' ^ 3) * a2 ^ 3) + (t * a2' ^ 3) * a2 ^ 3) := by ac_rfl
  rw [hre, CommRing.add_left_neg, add_zero]

/-- Monic-sign (`t * a2^3 - a1^3`) variant of `char3_cross_modulus_eliminant_sub`. -/
theorem char3_cross_modulus_eliminant_monic {R : Type u} [CommRing R] (h3 : (3 : R) = 0)
    (t a1 a2 a1' a2' : R) :
    (t * a2 ^ 3 - a1 ^ 3) * a2' ^ 3 - (t * a2' ^ 3 - a1' ^ 3) * a2 ^ 3 =
      (a1' * a2 - a1 * a2') ^ 3 := by
  rw [char3_frobenius_sub h3, mul_pow, mul_pow, sub_mul, sub_mul]
  have hcancel : (t * a2 ^ 3) * a2' ^ 3 = (t * a2' ^ 3) * a2 ^ 3 := by ac_rfl
  rw [hcancel]
  simp only [CommRing.sub_eq_add_neg, neg_add, neg_neg]
  have hre :
      ((t * a2' ^ 3) * a2 ^ 3 + -(a1 ^ 3 * a2' ^ 3)) +
          (-((t * a2' ^ 3) * a2 ^ 3) + a1' ^ 3 * a2 ^ 3) =
        (a1' ^ 3 * a2 ^ 3 + -(a1 ^ 3 * a2' ^ 3)) +
          ((t * a2' ^ 3) * a2 ^ 3 + -((t * a2' ^ 3) * a2 ^ 3)) := by ac_rfl
  rw [hre, add_right_neg, add_zero]

/-- Theorem 2b (`exp25` Shared-Factor Divisibility):
    Any cube-radical shared divisor `d` of `a1^3 - t * a2^3` and `a1'^3 - t * a2'^3`
    divides `a1 * a2' - a1' * a2`. -/
theorem char3_cross_modulus_dvd_eliminant {R : Type u} [CommRing R] (h3 : (3 : R) = 0)
    (d t a1 a2 a1' a2' : R)
    (hrad : ∀ z : R, ringDvd d (z ^ 3) → ringDvd d z)
    (h1 : ringDvd d (a1 ^ 3 - t * a2 ^ 3))
    (h2 : ringDvd d (a1' ^ 3 - t * a2' ^ 3)) :
    ringDvd d (a1 * a2' - a1' * a2) := by
  apply hrad
  rw [← char3_cross_modulus_eliminant_sub h3 t a1 a2 a1' a2']
  exact ringDvd_sub (ringDvd_mul_right h1 (a2' ^ 3)) (ringDvd_mul_right h2 (a2 ^ 3))

/-- Theorem 2c (`exp25` Degree Bound `deg D ≤ 2m`):
    Under any polynomial-like `DegreeBound R`, a cube-radical shared divisor `d` of
    `G = a1^3 - t * a2^3` and `G' = a1'^3 - t * a2'^3` with `deg a1, deg a2, deg a1', deg a2' ≤ m`
    and `a1 * a2' - a1' * a2 ≠ 0` satisfies `deg d ≤ 2 * m`. -/
theorem char3_cross_modulus_deg_le_two_m {R : Type u} [CommRing R] [DegreeBound R]
    (h3 : (3 : R) = 0) (m : Nat) (d t a1 a2 a1' a2' : R)
    (hrad : ∀ z : R, ringDvd d (z ^ 3) → ringDvd d z)
    (h1 : ringDvd d (a1 ^ 3 - t * a2 ^ 3))
    (h2 : ringDvd d (a1' ^ 3 - t * a2' ^ 3))
    (ha1 : DegreeBound.deg a1 ≤ m) (ha2 : DegreeBound.deg a2 ≤ m)
    (ha1' : DegreeBound.deg a1' ≤ m) (ha2' : DegreeBound.deg a2' ≤ m)
    (hne : a1 * a2' - a1' * a2 ≠ 0) :
    DegreeBound.deg d ≤ 2 * m := by
  have hdvd : ringDvd d (a1 * a2' - a1' * a2) :=
    char3_cross_modulus_dvd_eliminant h3 d t a1 a2 a1' a2' hrad h1 h2
  have hdeg_d : DegreeBound.deg d ≤ DegreeBound.deg (a1 * a2' - a1' * a2) :=
    DegreeBound.deg_le_of_dvd hdvd hne
  have hmul1 : DegreeBound.deg (a1 * a2') ≤ 2 * m := by
    have hm := DegreeBound.deg_mul_le a1 a2'
    omega
  have hmul2 : DegreeBound.deg (a1' * a2) ≤ 2 * m := by
    have hm := DegreeBound.deg_mul_le a1' a2
    omega
  have hsub : DegreeBound.deg (a1 * a2' - a1' * a2) ≤ max (DegreeBound.deg (a1 * a2')) (DegreeBound.deg (a1' * a2)) :=
    DegreeBound.deg_sub_le (a1 * a2') (a1' * a2)
  omega

/-- Theorem 2d (`exp30` Same-`A1` Cross-`A2` Difference Identity):
    Over any Char-3 commutative ring `R`,
    `(t * a2^3 - a1^3) - (t * a2'^3 - a1^3) = t * (a2 - a2')^3`. -/
theorem char3_same_a1_diff_eq {R : Type u} [CommRing R] (h3 : (3 : R) = 0)
    (t a1 a2 a2' : R) :
    (t * a2 ^ 3 - a1 ^ 3) - (t * a2' ^ 3 - a1 ^ 3) = t * (a2 - a2') ^ 3 := by
  rw [char3_frobenius_sub h3, mul_sub]
  simp only [CommRing.sub_eq_add_neg, neg_add, neg_neg]
  have hre :
      (t * a2 ^ 3 + -(a1 ^ 3)) + (-(t * a2' ^ 3) + a1 ^ 3) =
        (t * a2 ^ 3 + -(t * a2' ^ 3)) + (-(a1 ^ 3) + a1 ^ 3) := by ac_rfl
  rw [hre, CommRing.add_left_neg, add_zero]

/-- Theorem 2e (`exp30` Shared-Factor Divisibility `gcd(G1, G2) ∣ T(A2 - A2')`):
    For any cube-radical divisor `d` of both `G1 = t * a2^3 - a1^3` and `G2 = t * a2'^3 - a1^3`,
    `d` divides `t * (a2 - a2')` (even without assuming `gcd(d, t) = 1`, via `(t u)^3 = t^2 * (t u^3)`). -/
theorem char3_same_a1_dvd_t_diff {R : Type u} [CommRing R] (h3 : (3 : R) = 0)
    (d t a1 a2 a2' : R)
    (hrad : ∀ z : R, ringDvd d (z ^ 3) → ringDvd d z)
    (h1 : ringDvd d (t * a2 ^ 3 - a1 ^ 3))
    (h2 : ringDvd d (t * a2' ^ 3 - a1 ^ 3)) :
    ringDvd d (t * (a2 - a2')) := by
  have hd_diff : ringDvd d (t * (a2 - a2') ^ 3) := by
    rw [← char3_same_a1_diff_eq h3 t a1 a2 a2']
    exact ringDvd_sub h1 h2
  have hpow_id : (t * (a2 - a2')) ^ 3 = t ^ 2 * (t * (a2 - a2') ^ 3) := by
    rw [mul_pow, pow_three t, pow_two t]
    ac_rfl
  apply hrad
  rw [hpow_id]
  exact ringDvd_mul_left (t ^ 2) hd_diff

/-- Theorem 2f (`exp30` Degree Bound `deg gcd(G1, G2) ≤ m` for Monic `A2, A2'`):
    If `deg t ≤ 1`, `a2 = lead + r2` and `a2' = lead + r2'` share leading term `lead` with
    `deg r2 ≤ m - 1`, `deg r2' ≤ m - 1` (`1 ≤ m`), and `t * (a2 - a2') ≠ 0`, then `deg d ≤ m`. -/
theorem char3_same_a1_deg_le_m {R : Type u} [CommRing R] [DegreeBound R]
    (h3 : (3 : R) = 0) (m : Nat) (hm : 1 ≤ m) (d t a1 lead r2 r2' : R)
    (hrad : ∀ z : R, ringDvd d (z ^ 3) → ringDvd d z)
    (h1 : ringDvd d (t * (lead + r2) ^ 3 - a1 ^ 3))
    (h2 : ringDvd d (t * (lead + r2') ^ 3 - a1 ^ 3))
    (ht : DegreeBound.deg t ≤ 1)
    (hr2 : DegreeBound.deg r2 ≤ m - 1)
    (hr2' : DegreeBound.deg r2' ≤ m - 1)
    (hne : t * ((lead + r2) - (lead + r2')) ≠ 0) :
    DegreeBound.deg d ≤ m := by
  have hdvd : ringDvd d (t * ((lead + r2) - (lead + r2'))) :=
    char3_same_a1_dvd_t_diff h3 d t a1 (lead + r2) (lead + r2') hrad h1 h2
  have hdeg_d : DegreeBound.deg d ≤ DegreeBound.deg (t * ((lead + r2) - (lead + r2'))) :=
    DegreeBound.deg_le_of_dvd hdvd hne
  have hcancel : (lead + r2) - (lead + r2') = r2 - r2' := by
    simp only [CommRing.sub_eq_add_neg, neg_add]
    have hre : (lead + r2) + (-lead + -r2') = (r2 + -r2') + (lead + -lead) := by ac_rfl
    rw [hre, add_right_neg, add_zero, CommRing.add_comm]
  have hdeg_diff : DegreeBound.deg ((lead + r2) - (lead + r2')) ≤ m - 1 := by
    rw [hcancel]
    have hsub := DegreeBound.deg_sub_le r2 r2'
    omega
  have hdeg_mul := DegreeBound.deg_mul_le t ((lead + r2) - (lead + r2'))
  omega

/-! ### Section 3: `exp30` `k = 1` Diagonal Half-Closure Bound Framework (`D4` + `I_off`) -/

/-- Squared Frobenius norm of a list-indexed matrix `M`. -/
def frobSqList {ρ : Type u} {κ : Type v} {R : Type w} [CommRing R]
    (rows : List ρ) (cols : List κ) (M : ρ → κ → R) : R :=
  sumList rows (fun r => sumList cols (fun c => (M r c) ^ 2))

/-- Frobenius inner product of two list-indexed matrices `M1, M2`. -/
def matInnerList {ρ : Type u} {κ : Type v} {R : Type w} [CommRing R]
    (rows : List ρ) (cols : List κ) (M1 M2 : ρ → κ → R) : R :=
  sumList rows (fun r => sumList cols (fun c => M1 r c * M2 r c))

/-- Squared Frobenius norm over finite index types `ρ, κ`. -/
def frobSqFin {ρ : Type u} {κ : Type v} {R : Type w} [CommRing R] [FinIndex ρ] [FinIndex κ]
    (M : ρ → κ → R) : R :=
  frobSqList FinIndex.elems FinIndex.elems M

/-- Frobenius inner product over finite index types `ρ, κ`. -/
def matInnerFin {ρ : Type u} {κ : Type v} {R : Type w} [CommRing R] [FinIndex ρ] [FinIndex κ]
    (M1 M2 : ρ → κ → R) : R :=
  matInnerList FinIndex.elems FinIndex.elems M1 M2

theorem matInnerList_self {ρ : Type u} {κ : Type v} {R : Type w} [CommRing R]
    (rows : List ρ) (cols : List κ) (M : ρ → κ → R) :
    matInnerList rows cols M M = frobSqList rows cols M := by
  apply sumList_congr
  intro r _
  apply sumList_congr
  intro c _
  rw [pow_two]

theorem matInnerList_symm {ρ : Type u} {κ : Type v} {R : Type w} [CommRing R]
    (rows : List ρ) (cols : List κ) (M1 M2 : ρ → κ → R) :
    matInnerList rows cols M1 M2 = matInnerList rows cols M2 M1 := by
  apply sumList_congr
  intro r _
  apply sumList_congr
  intro c _
  rw [CommRing.mul_comm]

/-- Entrywise expansion of `(∑_{i ∈ xs} f i)^2` into `∑_i ∑_j f i * f j`. -/
theorem sumList_sq_eq_double {ι : Type u} {R : Type v} [CommRing R]
    (xs : List ι) (f : ι → R) :
    (sumList xs f) ^ 2 = sumList xs (fun i => sumList xs (fun j => f i * f j)) := by
  rw [pow_two, ← sumList_mul_right xs f (sumList xs f)]
  apply sumList_congr
  intro i _
  rw [sumList_mul_left]

/-- Exact `Diag + I_off` scalar decomposition on any `Nodup` list (`[CommRing R]`). -/
theorem sumList_sq_eq_diag_add_off_nodup {ι : Type u} {R : Type v} [DecidableEq ι] [CommRing R]
    (xs : List ι) (hnd : xs.Nodup) (f : ι → R) :
    (sumList xs f) ^ 2 =
      sumList xs (fun i => (f i) ^ 2) +
        sumList xs (fun i => sumList xs (fun j => if i = j then 0 else f i * f j)) := by
  rw [sumList_sq_eq_double, sumList_diag_add_off xs hnd (fun i j => f i * f j)]
  congr 1
  apply sumList_congr
  intro i _
  rw [pow_two]

/-- Exact `Diag + 2 * StrictOff` scalar decomposition on any list (`[CommRing R]`). -/
theorem sumList_sq_eq_diag_add_two_strict {ι : Type u} {R : Type v} [CommRing R]
    (xs : List ι) (f : ι → R) :
    (sumList xs f) ^ 2 =
      sumList xs (fun i => (f i) ^ 2) +
        (2 : R) * sumStrictPairs xs (fun i j => f i * f j) := by
  rw [sumList_sq_eq_double, sumList_diag_add_two_strict xs (fun i j => f i * f j)
    (fun x y => CommRing.mul_comm (f x) (f y))]
  congr 1
  apply sumList_congr
  intro i _
  rw [pow_two]

/-- Exact Frobenius-norm Gram expansion for `T_avg = ∑_{i ∈ xs} T i`. -/
theorem frobSqList_sumList_eq_double {ι : Type u} {ρ : Type v} {κ : Type w} {R : Type z}
    [CommRing R] (xs : List ι) (rows : List ρ) (cols : List κ) (T : ι → ρ → κ → R) :
    frobSqList rows cols (fun r c => sumList xs (fun i => T i r c)) =
      sumList xs (fun i => sumList xs (fun j => matInnerList rows cols (T i) (T j))) := by
  unfold frobSqList matInnerList
  have h1 :
      sumList rows (fun r => sumList cols (fun c => (sumList xs (fun i => T i r c)) ^ 2)) =
        sumList rows (fun r => sumList cols (fun c =>
          sumList xs (fun i => sumList xs (fun j => T i r c * T j r c)))) :=
    sumList_congr (fun r _ => sumList_congr (fun c _ => sumList_sq_eq_double xs (fun i => T i r c)))
  rw [h1]
  rw [sumList_congr (fun r _ => sumList_comm cols xs (fun c i =>
    sumList xs (fun j => T i r c * T j r c)))]
  rw [sumList_comm rows xs]
  apply sumList_congr
  intro i _
  rw [sumList_congr (fun r _ => sumList_comm cols xs (fun c j => T i r c * T j r c))]
  rw [sumList_comm rows xs]

/-- Theorem 3a (`exp30` Exact `Diag + I_off` Decomposition on `Nodup` Lists):
    `||∑_i T_i||_F^2 = ∑_i ||T_i||_F^2 + ∑_{i ≠ j} ⟨T_i, T_j⟩_F`. -/
theorem frobSqList_sumList_eq_diag_add_off_nodup {ι : Type u} {ρ : Type v} {κ : Type w} {R : Type z}
    [DecidableEq ι] [CommRing R] (xs : List ι) (hnd : xs.Nodup)
    (rows : List ρ) (cols : List κ) (T : ι → ρ → κ → R) :
    frobSqList rows cols (fun r c => sumList xs (fun i => T i r c)) =
      sumList xs (fun i => frobSqList rows cols (T i)) +
        sumList xs (fun i => sumList xs (fun j =>
          if i = j then 0 else matInnerList rows cols (T i) (T j))) := by
  rw [frobSqList_sumList_eq_double,
    sumList_diag_add_off xs hnd (fun i j => matInnerList rows cols (T i) (T j))]
  congr 1
  apply sumList_congr
  intro i _
  exact matInnerList_self rows cols (T i)

/-- Strict upper-triangular `Diag + 2 * ∑_{i < j} ⟨T_i, T_j⟩_F` decomposition (any `List ι`). -/
theorem frobSqList_sumList_eq_diag_add_two_strict {ι : Type u} {ρ : Type v} {κ : Type w} {R : Type z}
    [CommRing R] (xs : List ι) (rows : List ρ) (cols : List κ) (T : ι → ρ → κ → R) :
    frobSqList rows cols (fun r c => sumList xs (fun i => T i r c)) =
      sumList xs (fun i => frobSqList rows cols (T i)) +
        (2 : R) * sumStrictPairs xs (fun i j => matInnerList rows cols (T i) (T j)) := by
  rw [frobSqList_sumList_eq_double,
    sumList_diag_add_two_strict xs (fun i j => matInnerList rows cols (T i) (T j))
      (fun i j => matInnerList_symm rows cols (T i) (T j))]
  congr 1
  apply sumList_congr
  intro i _
  exact matInnerList_self rows cols (T i)

/-- Exact `Diag + I_off` scalar decomposition over `Fin K` (`[CommRing R]`). -/
theorem sumFin_sq_eq_diag_add_off_fin {R : Type u} [CommRing R] {K : Nat} (f : Fin K → R) :
    (sumFin f) ^ 2 =
      sumFin (fun i : Fin K => (f i) ^ 2) +
        sumFin (fun i : Fin K => sumFin (fun j : Fin K => if i = j then 0 else f i * f j)) :=
  sumList_sq_eq_diag_add_off_nodup (List.finRange K) (List.nodup_finRange K) f

/-- Theorem 3b (`exp30` Exact `Diag + I_off` Decomposition over `Fin`):
    `||∑_{i : Fin K} T_i||_F^2 = ∑_i ||T_i||_F^2 + ∑_{i ≠ j} ⟨T_i, T_j⟩_F`. -/
theorem frobSqFin_sum_eq_diag_add_off_fin {R : Type u} [CommRing R] {K R_rows C_cols : Nat}
    (T : Fin K → Fin R_rows → Fin C_cols → R) :
    frobSqFin (fun r c => sumFin (fun i : Fin K => T i r c)) =
      sumFin (fun i : Fin K => frobSqFin (T i)) +
        sumFin (fun i : Fin K => sumFin (fun j : Fin K =>
          if i = j then 0 else matInnerFin (T i) (T j))) :=
  frobSqList_sumList_eq_diag_add_off_nodup (List.finRange K) (List.nodup_finRange K)
    (List.finRange R_rows) (List.finRange C_cols) T

/-- Strict upper-triangular `Diag + 2 * ∑_{i < j} ⟨T_i, T_j⟩_F` decomposition over `Fin`. -/
theorem frobSqFin_sum_eq_diag_add_two_strict_fin {R : Type u} [CommRing R] {K R_rows C_cols : Nat}
    (T : Fin K → Fin R_rows → Fin C_cols → R) :
    frobSqFin (fun r c => sumFin (fun i : Fin K => T i r c)) =
      sumFin (fun i : Fin K => frobSqFin (T i)) +
        (2 : R) * sumStrictPairs (List.finRange K) (fun i j => matInnerFin (T i) (T j)) :=
  frobSqList_sumList_eq_diag_add_two_strict (List.finRange K)
    (List.finRange R_rows) (List.finRange C_cols) T

/-- Theorem 3c (`exp30` Exact `v = 0` / `v ≠ 0` Split `Diag = Diag_0 + Diag_nz` over `Fin`):
    `∑_i ∑_v C(i, v) = ∑_i C(i, v0) + ∑_i ∑_{v ≠ v0} C(i, v)`. -/
theorem diag_v0_vnz_split_fin {ι : Type u} {R : Type v} [CommRing R] [FinIndex ι]
    {V : Nat} (v0 : Fin V) (C : ι → Fin V → R) :
    sumFin (fun i : ι => sumFin (fun v : Fin V => C i v)) =
      sumFin (fun i : ι => C i v0) +
        sumFin (fun i : ι => sumFin (fun v : Fin V => if v = v0 then 0 else C i v)) := by
  unfold sumFin
  change sumList FinIndex.elems (fun i : ι => sumList (List.finRange V) (fun v : Fin V => C i v)) =
    sumList FinIndex.elems (fun i : ι => C i v0) +
      sumList FinIndex.elems (fun i : ι => sumList (List.finRange V) (fun v : Fin V => if v = v0 then 0 else C i v))
  have hrow :
      sumList FinIndex.elems (fun i : ι => sumList (List.finRange V) (fun v : Fin V => C i v)) =
        sumList FinIndex.elems (fun i : ι =>
          C i v0 + sumList (List.finRange V) (fun v : Fin V => if v = v0 then 0 else C i v)) := by
    apply sumList_congr
    intro i _
    exact sumList_split_elem (List.finRange V) (List.nodup_finRange V)
      (List.mem_finRange v0) (C i)
  rw [hrow, sumList_add]

/-! #### `Nat` Versions of the `Diag + I_off` & `v = 0` Split Framework -/

/-- Squared Frobenius norm of a `Nat`-valued matrix over `Fin R_rows × Fin C_cols`. -/
def frobSqFinNat {R_rows C_cols : Nat} (M : Fin R_rows → Fin C_cols → Nat) : Nat :=
  sumFin (fun r : Fin R_rows => sumFin (fun c : Fin C_cols => (M r c) ^ 2))

/-- Frobenius inner product of `Nat`-valued matrices over `Fin R_rows × Fin C_cols`. -/
def matInnerFinNat {R_rows C_cols : Nat} (M1 M2 : Fin R_rows → Fin C_cols → Nat) : Nat :=
  sumFin (fun r : Fin R_rows => sumFin (fun c : Fin C_cols => M1 r c * M2 r c))

theorem sumListNat_sq_eq_double {ι : Type u} (xs : List ι) (f : ι → Nat) :
    (sumList xs f) ^ 2 = sumList xs (fun i => sumList xs (fun j => f i * f j)) := by
  rw [Nat.pow_two, ← sumListNat_mul_right xs f (sumList xs f)]
  apply sumListNat_congr
  intro i _
  rw [sumListNat_mul_left]

/-- Exact `Diag + I_off` scalar decomposition over `Fin K` in `Nat`. -/
theorem sumFinNat_sq_eq_diag_add_off_fin {K : Nat} (f : Fin K → Nat) :
    (sumFin f) ^ 2 =
      sumFin (fun i : Fin K => (f i) ^ 2) +
        sumFin (fun i : Fin K => sumFin (fun j : Fin K => if i = j then 0 else f i * f j)) := by
  unfold sumFin
  change (sumList (List.finRange K) f) ^ 2 =
    sumList (List.finRange K) (fun i => (f i) ^ 2) +
      sumList (List.finRange K) (fun i => sumList (List.finRange K) (fun j => if i = j then 0 else f i * f j))
  rw [sumListNat_sq_eq_double, sumListNat_diag_add_off (List.finRange K) (List.nodup_finRange K)]
  congr 1
  apply sumListNat_congr
  intro i _
  rw [Nat.pow_two]

theorem frobSqFinNat_sum_eq_diag_add_off_fin {K R_rows C_cols : Nat}
    (T : Fin K → Fin R_rows → Fin C_cols → Nat) :
    frobSqFinNat (fun r c => sumFin (fun i : Fin K => T i r c)) =
      sumFin (fun i : Fin K => frobSqFinNat (T i)) +
        sumFin (fun i : Fin K => sumFin (fun j : Fin K =>
          if i = j then 0 else matInnerFinNat (T i) (T j))) := by
  unfold frobSqFinNat matInnerFinNat sumFin
  change sumList (List.finRange R_rows) (fun r => sumList (List.finRange C_cols) (fun c =>
      (sumList (List.finRange K) (fun i => T i r c)) ^ 2)) =
    sumList (List.finRange K) (fun i => sumList (List.finRange R_rows) (fun r =>
      sumList (List.finRange C_cols) (fun c => (T i r c) ^ 2))) +
    sumList (List.finRange K) (fun i => sumList (List.finRange K) (fun j =>
      if i = j then 0 else sumList (List.finRange R_rows) (fun r =>
        sumList (List.finRange C_cols) (fun c => T i r c * T j r c))))
  have h1 :
      sumList (List.finRange R_rows) (fun r => sumList (List.finRange C_cols) (fun c =>
          (sumList (List.finRange K) (fun i => T i r c)) ^ 2)) =
        sumList (List.finRange R_rows) (fun r => sumList (List.finRange C_cols) (fun c =>
          sumList (List.finRange K) (fun i => sumList (List.finRange K) (fun j => T i r c * T j r c)))) :=
    sumListNat_congr (fun r _ => sumListNat_congr (fun c _ =>
      sumListNat_sq_eq_double (List.finRange K) (fun i => T i r c)))
  rw [h1]
  rw [sumListNat_congr (fun r _ => sumListNat_comm (List.finRange C_cols) (List.finRange K)
    (fun c i => sumList (List.finRange K) (fun j => T i r c * T j r c)))]
  rw [sumListNat_comm (List.finRange R_rows) (List.finRange K)]
  have hswap :
      sumList (List.finRange K) (fun i => sumList (List.finRange R_rows) (fun r =>
        sumList (List.finRange C_cols) (fun c => sumList (List.finRange K) (fun j => T i r c * T j r c)))) =
      sumList (List.finRange K) (fun i => sumList (List.finRange K) (fun j =>
        sumList (List.finRange R_rows) (fun r => sumList (List.finRange C_cols) (fun c => T i r c * T j r c)))) := by
    apply sumListNat_congr
    intro i _
    rw [sumListNat_congr (fun r _ => sumListNat_comm (List.finRange C_cols) (List.finRange K)
      (fun c j => T i r c * T j r c))]
    exact sumListNat_comm (List.finRange R_rows) (List.finRange K) _
  rw [hswap, sumListNat_diag_add_off (List.finRange K) (List.nodup_finRange K)]
  congr 1
  apply sumListNat_congr
  intro i _
  apply sumListNat_congr
  intro r _
  apply sumListNat_congr
  intro c _
  rw [Nat.pow_two]

theorem diag_v0_vnz_split_fin_nat {ι : Type u} [FinIndex ι] {V : Nat}
    (v0 : Fin V) (C : ι → Fin V → Nat) :
    sumFin (fun i : ι => sumFin (fun v : Fin V => C i v)) =
      sumFin (fun i : ι => C i v0) +
        sumFin (fun i : ι => sumFin (fun v : Fin V => if v = v0 then 0 else C i v)) := by
  unfold sumFin
  change sumList FinIndex.elems (fun i : ι => sumList (List.finRange V) (fun v : Fin V => C i v)) =
    sumList FinIndex.elems (fun i : ι => C i v0) +
      sumList FinIndex.elems (fun i : ι => sumList (List.finRange V) (fun v : Fin V => if v = v0 then 0 else C i v))
  have hrow :
      sumList FinIndex.elems (fun i : ι => sumList (List.finRange V) (fun v : Fin V => C i v)) =
        sumList FinIndex.elems (fun i : ι =>
          C i v0 + sumList (List.finRange V) (fun v : Fin V => if v = v0 then 0 else C i v)) := by
    apply sumListNat_congr
    intro i _
    exact sumListNat_split_elem (List.finRange V) (List.nodup_finRange V)
      (List.mem_finRange v0) (C i)
  rw [hrow, sumListNat_add]

/-! #### `k1_half_closure_bound` & End-to-End `k = 1` Cauchy–Schwarz + `D4` Closure -/

/-- Theorem 3d (`exp30` `k1_half_closure_bound` over any `LinearOrderedCommRing R`):
    If `|Sigma|^2 ≤ N * FrobSq` (with `0 ≤ N`), `FrobSq = Diag + I_off`, `Diag ≤ Diag0 + Diag_nz`,
    `Diag0 ≤ B0`, `Diag_nz ≤ B1`, and `I_off ≤ B2`, then `|Sigma|^2 ≤ N * (B0 + B1 + B2)`. -/
theorem k1_half_closure_bound {R : Type u} [LinearOrderedCommRing R]
    {SigmaSq N FrobSq Diag I_off Diag0 Diag_nz B0 B1 B2 : R}
    (hN : 0 ≤ N)
    (hCS : SigmaSq ≤ N * FrobSq)
    (hFrob : FrobSq = Diag + I_off)
    (hDiag : Diag ≤ Diag0 + Diag_nz)
    (hB0 : Diag0 ≤ B0)
    (hB1 : Diag_nz ≤ B1)
    (hB2 : I_off ≤ B2) :
    SigmaSq ≤ N * (B0 + B1 + B2) := by
  have hD : Diag ≤ B0 + B1 := LinearOrderedCommRing.le_trans hDiag (add_le_add hB0 hB1)
  have hF_le : FrobSq ≤ B0 + B1 + B2 := by
    rw [hFrob]
    exact add_le_add hD hB2
  exact LinearOrderedCommRing.le_trans hCS (mul_le_mul_of_nonneg_left hF_le hN)

/-- Explicit `Int` specialization of `k1_half_closure_bound`. -/
theorem k1_half_closure_bound_int
    {SigmaSq N FrobSq Diag I_off Diag0 Diag_nz B0 B1 B2 : Int}
    (hN : 0 ≤ N)
    (hCS : SigmaSq ≤ N * FrobSq)
    (hFrob : FrobSq = Diag + I_off)
    (hDiag : Diag ≤ Diag0 + Diag_nz)
    (hB0 : Diag0 ≤ B0)
    (hB1 : Diag_nz ≤ B1)
    (hB2 : I_off ≤ B2) :
    SigmaSq ≤ N * (B0 + B1 + B2) :=
  k1_half_closure_bound hN hCS hFrob hDiag hB0 hB1 hB2

/-- Explicit `Rat` specialization of `k1_half_closure_bound`. -/
theorem k1_half_closure_bound_rat
    {SigmaSq N FrobSq Diag I_off Diag0 Diag_nz B0 B1 B2 : Rat}
    (hN : 0 ≤ N)
    (hCS : SigmaSq ≤ N * FrobSq)
    (hFrob : FrobSq = Diag + I_off)
    (hDiag : Diag ≤ Diag0 + Diag_nz)
    (hB0 : Diag0 ≤ B0)
    (hB1 : Diag_nz ≤ B1)
    (hB2 : I_off ≤ B2) :
    SigmaSq ≤ N * (B0 + B1 + B2) :=
  k1_half_closure_bound hN hCS hFrob hDiag hB0 hB1 hB2

/-- Explicit `Nat` specialization of `k1_half_closure_bound`. -/
theorem k1_half_closure_bound_nat
    {SigmaSq N FrobSq Diag I_off Diag0 Diag_nz B0 B1 B2 : Nat}
    (hCS : SigmaSq ≤ N * FrobSq)
    (hFrob : FrobSq = Diag + I_off)
    (hDiag : Diag ≤ Diag0 + Diag_nz)
    (hB0 : Diag0 ≤ B0)
    (hB1 : Diag_nz ≤ B1)
    (hB2 : I_off ≤ B2) :
    SigmaSq ≤ N * (B0 + B1 + B2) := by
  have hF_le : FrobSq ≤ B0 + B1 + B2 := by
    rw [hFrob]
    exact Nat.add_le_add (Nat.le_trans hDiag (Nat.add_le_add hB0 hB1)) hB2
  exact Nat.le_trans hCS (Nat.mul_le_mul_left N hF_le)

/-! #### End-to-End Cauchy–Schwarz + `Diag + I_off` + `D4` Bound -/

private def sumUpperSqDiff {κ : Type u} {R : Type v} [CommRing R] (f : κ → R) : List κ → R
  | [] => 0
  | a :: as => sumList as (fun x => (f a - f x) ^ 2) + sumUpperSqDiff f as

private theorem sumUpperSqDiff_nonneg {κ : Type u} {R : Type v} [LinearOrderedCommRing R]
    (cols : List κ) (f : κ → R) : 0 ≤ sumUpperSqDiff f cols := by
  induction cols with
  | nil => exact LinearOrderedCommRing.le_refl 0
  | cons a as ih =>
    have h1 : 0 ≤ sumList as (fun x => (f a - f x) ^ 2) :=
      sumList_nonneg as _ (fun _ _ => sq_nonneg _)
    have hsum : 0 + 0 ≤ sumList as (fun x => (f a - f x) ^ 2) + sumUpperSqDiff f as :=
      add_le_add h1 ih
    rwa [CommRing.zero_add] at hsum

private theorem sub_sq_eq {R : Type u} [CommRing R] (u v : R) :
    (u - v) ^ 2 = (u ^ 2 + v ^ 2) - (2 : R) * (u * v) := by
  calc
    (u - v) ^ 2 = (u - v) * (u - v) := pow_two (u - v)
    _ = u * (u - v) - v * (u - v) := sub_mul u v (u - v)
    _ = (u * u - u * v) - (v * u - v * v) := by rw [mul_sub, mul_sub]
    _ = (u * u + v * v) - (u * v + u * v) := by
        rw [CommRing.mul_comm v u]
        simp only [CommRing.sub_eq_add_neg, neg_add, neg_neg]
        ac_rfl
    _ = (u ^ 2 + v ^ 2) - (2 : R) * (u * v) := by
        rw [pow_two u, pow_two v, two_mul (u * v)]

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

private theorem cauchy_schwarz_gap_eq {κ : Type u} {R : Type v} [CommRing R]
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
      simp only [CommRing.sub_eq_add_neg, neg_add]
      have hre : (n * (f a) ^ 2 + n * Q) + ((f a) ^ 2 + Q) +
            (-((f a) ^ 2) + -(S ^ 2) + -((2 : R) * (f a * S))) =
          (n * (f a) ^ 2 + Q + -((2 : R) * (f a * S))) + (n * Q + -(S ^ 2)) +
            ((f a) ^ 2 + -((f a) ^ 2)) := by ac_rfl
      rw [hre, add_right_neg, add_zero, CommRing.add_comm]
    change ((as.length + 1 : Nat) : R) * ((f a) ^ 2 + Q) - (f a + S) ^ 2 =
      sumList as (fun x => (f a - f x) ^ 2) + sumUpperSqDiff f as
    rw [hstep, sumList_sq_diff, ih]

private theorem cauchy_schwarz_sumList_one {κ : Type u} {R : Type v} [LinearOrderedCommRing R]
    (cols : List κ) (f : κ → R) :
    (sumList cols f) ^ 2 ≤ (cols.length : R) * sumList cols (fun j => (f j) ^ 2) := by
  apply le_of_sub_nonneg
  rw [cauchy_schwarz_gap_eq]
  exact sumUpperSqDiff_nonneg cols f

private theorem row_sq_sum_le_frob_sq {ι : Type u} {κ : Type v} {R : Type w} [LinearOrderedCommRing R]
    (rows : List ι) (cols : List κ) (M : ι → κ → R) {s0 : ι} (hs0 : s0 ∈ rows) :
    sumList cols (fun j => (M s0 j) ^ 2) ≤ frobSqList rows cols M := by
  apply mem_le_sumList hs0
  intro i _
  exact sumList_nonneg cols _ (fun _ _ => sq_nonneg _)

/-- Nonnegativity of `Nat` casts in any `LinearOrderedCommRing`. -/
theorem natCast_nonneg {R : Type u} [LinearOrderedCommRing R] (n : Nat) : (0 : R) ≤ (n : R) := by
  induction n with
  | zero =>
    rw [CommRing.natCast_zero]
    exact LinearOrderedCommRing.le_refl 0
  | succ n ih =>
    rw [CommRing.natCast_succ]
    have h1 : (0 : R) ≤ (1 : R) := by
      have hsq : (0 : R) ≤ (1 : R) ^ 2 := sq_nonneg (1 : R)
      rwa [pow_two, CommRing.one_mul] at hsq
    have hsum := add_le_add ih h1
    rwa [CommRing.zero_add] at hsum

/-- Theorem 3e (`exp30` End-to-End `k = 1` Cauchy–Schwarz + `Diag + I_off` + `D4` Closure over `Fin`):
    Combining Cauchy–Schwarz on `T_avg`, `FrobSq(T_avg) = Diag + I_off`, and `Diag = Diag_0 + Diag_nz`
    proves `|∑_c T_avg(s0, c)|^2 ≤ C_cols * (B0 + B1 + B2)`. -/
theorem k1_cauchy_schwarz_D4_closure_fin {R : Type u} [LinearOrderedCommRing R]
    {K R_rows C_cols V : Nat}
    (T : Fin K → Fin R_rows → Fin C_cols → R)
    (s0 : Fin R_rows) (v0 : Fin V)
    (C : Fin K → Fin V → R)
    (hParseval : ∀ i : Fin K, frobSqFin (T i) = sumFin (fun v : Fin V => C i v))
    {B0 B1 B2 : R}
    (hB0 : sumFin (fun i : Fin K => C i v0) ≤ B0)
    (hB1 : sumFin (fun i : Fin K => sumFin (fun v : Fin V => if v = v0 then 0 else C i v)) ≤ B1)
    (hB2 : sumFin (fun i : Fin K => sumFin (fun j : Fin K =>
      if i = j then 0 else matInnerFin (T i) (T j))) ≤ B2) :
    (sumFin (fun c : Fin C_cols => sumFin (fun i : Fin K => T i s0 c))) ^ 2 ≤
      (C_cols : R) * (B0 + B1 + B2) := by
  let Tavg : Fin R_rows → Fin C_cols → R := fun r c => sumFin (fun i : Fin K => T i r c)
  have hcs1 : (sumFin (fun c : Fin C_cols => Tavg s0 c)) ^ 2 ≤
      (C_cols : R) * sumFin (fun c : Fin C_cols => (Tavg s0 c) ^ 2) := by
    have h := cauchy_schwarz_sumList_one (List.finRange C_cols) (fun c => Tavg s0 c)
    rwa [List.length_finRange] at h
  have hcs2 : (C_cols : R) * sumFin (fun c : Fin C_cols => (Tavg s0 c) ^ 2) ≤
      (C_cols : R) * frobSqFin Tavg :=
    mul_le_mul_of_nonneg_left
      (row_sq_sum_le_frob_sq (List.finRange R_rows) (List.finRange C_cols) Tavg
        (List.mem_finRange s0))
      (natCast_nonneg C_cols)
  have hCS : (sumFin (fun c : Fin C_cols => Tavg s0 c)) ^ 2 ≤ (C_cols : R) * frobSqFin Tavg :=
    LinearOrderedCommRing.le_trans hcs1 hcs2
  have hFrob : frobSqFin Tavg =
      sumFin (fun i : Fin K => frobSqFin (T i)) +
        sumFin (fun i : Fin K => sumFin (fun j : Fin K =>
          if i = j then 0 else matInnerFin (T i) (T j))) :=
    frobSqFin_sum_eq_diag_add_off_fin T
  have hDiag_eq : sumFin (fun i : Fin K => frobSqFin (T i)) =
      sumFin (fun i : Fin K => C i v0) +
        sumFin (fun i : Fin K => sumFin (fun v : Fin V => if v = v0 then 0 else C i v)) := by
    have hP : sumFin (fun i : Fin K => frobSqFin (T i)) =
        sumFin (fun i : Fin K => sumFin (fun v : Fin V => C i v)) :=
      sumList_congr (fun i _ => hParseval i)
    rw [hP]
    exact diag_v0_vnz_split_fin v0 C
  exact k1_half_closure_bound (natCast_nonneg C_cols) hCS hFrob
    (hDiag_eq ▸ LinearOrderedCommRing.le_refl _) hB0 hB1 hB2

/-- Explicit `Int` specialization of `k1_cauchy_schwarz_D4_closure_fin`. -/
theorem k1_cauchy_schwarz_D4_closure_fin_int {K R_rows C_cols V : Nat}
    (T : Fin K → Fin R_rows → Fin C_cols → Int)
    (s0 : Fin R_rows) (v0 : Fin V)
    (C : Fin K → Fin V → Int)
    (hParseval : ∀ i : Fin K, frobSqFin (T i) = sumFin (fun v : Fin V => C i v))
    {B0 B1 B2 : Int}
    (hB0 : sumFin (fun i : Fin K => C i v0) ≤ B0)
    (hB1 : sumFin (fun i : Fin K => sumFin (fun v : Fin V => if v = v0 then 0 else C i v)) ≤ B1)
    (hB2 : sumFin (fun i : Fin K => sumFin (fun j : Fin K =>
      if i = j then 0 else matInnerFin (T i) (T j))) ≤ B2) :
    (sumFin (fun c : Fin C_cols => sumFin (fun i : Fin K => T i s0 c))) ^ 2 ≤
      (C_cols : Int) * (B0 + B1 + B2) :=
  k1_cauchy_schwarz_D4_closure_fin T s0 v0 C hParseval hB0 hB1 hB2

/-- Explicit `Rat` specialization of `k1_cauchy_schwarz_D4_closure_fin`. -/
theorem k1_cauchy_schwarz_D4_closure_fin_rat {K R_rows C_cols V : Nat}
    (T : Fin K → Fin R_rows → Fin C_cols → Rat)
    (s0 : Fin R_rows) (v0 : Fin V)
    (C : Fin K → Fin V → Rat)
    (hParseval : ∀ i : Fin K, frobSqFin (T i) = sumFin (fun v : Fin V => C i v))
    {B0 B1 B2 : Rat}
    (hB0 : sumFin (fun i : Fin K => C i v0) ≤ B0)
    (hB1 : sumFin (fun i : Fin K => sumFin (fun v : Fin V => if v = v0 then 0 else C i v)) ≤ B1)
    (hB2 : sumFin (fun i : Fin K => sumFin (fun j : Fin K =>
      if i = j then 0 else matInnerFin (T i) (T j))) ≤ B2) :
    (sumFin (fun c : Fin C_cols => sumFin (fun i : Fin K => T i s0 c))) ^ 2 ≤
      (C_cols : Rat) * (B0 + B1 + B2) :=
  k1_cauchy_schwarz_D4_closure_fin T s0 v0 C hParseval hB0 hB1 hB2

/-- Exact `D4` `v = 0` combinatorics (`3^m * 3^(m+1) * 3^(2m+1) = 3^(4m+2)`). -/
theorem d4_v0_term_count (m : Nat) :
    3 ^ m * 3 ^ (m + 1) * 3 ^ (2 * m + 1) = 3 ^ (4 * m + 2) := by
  rw [← Nat.pow_add, ← Nat.pow_add]
  congr 1
  omega

/-- Exact `D4` `k = 1` Cauchy–Schwarz multiplier exponent (`3^(m+1) * 3^(4m+2) = 3^(5m+3)`). -/
theorem d4_k1_cs_exponent (m : Nat) :
    3 ^ (m + 1) * 3 ^ (4 * m + 2) = 3 ^ (5 * m + 3) := by
  rw [← Nat.pow_add]
  congr 1
  omega

/-! ### Section 4: Char-3 Exact Legendre Identity on `Fin 3` (`exp36`) -/

/-- Exact quadratic Legendre character `chi3 : Fin 3 → Int` (`0 ↦ 0, 1 ↦ 1, 2 ↦ -1`). -/
def chi3 (x : Fin 3) : Int :=
  match x.val with
  | 0 => 0
  | 1 => 1
  | _ => -1

theorem chi3_zero : chi3 0 = 0 := rfl
theorem chi3_one : chi3 1 = 1 := rfl
theorem chi3_two : chi3 2 = -1 := rfl

theorem chi3_vals (x : Fin 3) : chi3 x = -1 ∨ chi3 x = 0 ∨ chi3 x = 1 := by
  match x with
  | ⟨0, _⟩ => exact Or.inr (Or.inl rfl)
  | ⟨1, _⟩ => exact Or.inr (Or.inr rfl)
  | ⟨2, _⟩ => exact Or.inl rfl

theorem chi3_neg : ∀ x : Fin 3, chi3 (-x) = -chi3 x := by
  decide

/-- Theorem 4a (`exp36` Congruence `chi3 x ≡ x.val [mod 3]`):
    For every `x : Fin 3`, `3 ∣ (chi3 x - (x.val : Int))`. -/
theorem chi3_sub_val_dvd_three (x : Fin 3) : (3 : Int) ∣ (chi3 x - (x.val : Int)) := by
  match x with
  | ⟨0, _⟩ => exact ⟨0, rfl⟩
  | ⟨1, _⟩ => exact ⟨0, rfl⟩
  | ⟨2, _⟩ => exact ⟨-1, rfl⟩

/-- Exact Euclidean remainder identity `Int.emod (chi3 x) 3 = (x.val : Int)`. -/
theorem chi3_emod_three : ∀ x : Fin 3, (chi3 x).emod 3 = (x.val : Int) := by
  decide

/-- Exact remainder zero `(chi3 x - (x.val : Int)) % 3 = 0`. -/
theorem chi3_mod_three_eq : ∀ x : Fin 3, (chi3 x - (x.val : Int)) % 3 = 0 := by
  decide

/-- Theorem 4b (`exp36` Exact Multiplicativity):
    For all `x, y : Fin 3`, `chi3 (x * y) = chi3 x * chi3 y`. -/
theorem chi3_mul : ∀ x y : Fin 3, chi3 (x * y) = chi3 x * chi3 y := by
  decide

/-- Power multiplicativity of `chi3`: `chi3 (x ^ k) = (chi3 x) ^ k`. -/
theorem chi3_pow (x : Fin 3) (k : Nat) : chi3 (x ^ k) = (chi3 x) ^ k := by
  induction k with
  | zero =>
    rw [Fin.pow_zero, Int.pow_zero]
    rfl
  | succ k ih => rw [Fin.pow_succ, Int.pow_succ, chi3_mul, ih]

/-- List-product multiplicativity of `chi3`. -/
theorem chi3_prodList (xs : List (Fin 3)) :
    chi3 (prodList xs (fun x => x)) = prodList xs chi3 := by
  induction xs with
  | nil => rfl
  | cons a as ih =>
    change chi3 (a * prodList as (fun x => x)) = chi3 a * prodList as chi3
    rw [chi3_mul, ih]

/-- Lossless injection of `{-1, 0, 1}` modulo `3`: for `u, v ∈ {-1, 0, 1}`, `3 ∣ (u - v) ↔ u = v`. -/
theorem int_dvd_three_inj_pm1 {u v : Int}
    (hu : u = -1 ∨ u = 0 ∨ u = 1) (hv : v = -1 ∨ v = 0 ∨ v = 1) :
    (3 : Int) ∣ (u - v) ↔ u = v := by
  constructor
  · intro h
    rcases h with ⟨k, hk⟩
    rcases hu with rfl | rfl | rfl <;> rcases hv with rfl | rfl | rfl <;> omega
  · intro h
    subst h
    exact ⟨0, by omega⟩

private theorem neg_one_pow_pm1 (n : Nat) : (-1 : Int) ^ n = -1 ∨ (-1 : Int) ^ n = 1 := by
  induction n with
  | zero => exact Or.inr rfl
  | succ n ih =>
    rcases ih with h | h
    · exact Or.inr (by rw [Int.pow_succ, h]; decide)
    · exact Or.inl (by rw [Int.pow_succ, h]; decide)

private theorem neg_one_pow_sq (n : Nat) : ((-1 : Int) ^ n) * ((-1 : Int) ^ n) = 1 := by
  rcases neg_one_pow_pm1 n with h | h <;> rw [h] <;> decide

/-- Theorem 4c (`exp36` Lossless `μ ≡ (-1)^n * Disc (mod 3)` Kernel):
    Because `μ ∈ {-1, 0, 1}` injects into `Z/3Z`, for any `n : Nat` and `disc : Fin 3`,
    `3 ∣ ((-1)^n * μ - disc.val) ↔ μ = (-1)^n * chi3 disc`. -/
theorem exp36_mu_disc_mod3_iff (μ : Int) (hμ : μ = -1 ∨ μ = 0 ∨ μ = 1)
    (n : Nat) (disc : Fin 3) :
    (3 : Int) ∣ ((-1 : Int) ^ n * μ - (disc.val : Int)) ↔ μ = (-1 : Int) ^ n * chi3 disc := by
  have hsign : (-1 : Int) ^ n * μ = -1 ∨ (-1 : Int) ^ n * μ = 0 ∨ (-1 : Int) ^ n * μ = 1 := by
    rcases neg_one_pow_pm1 n with hs | hs <;> rcases hμ with rfl | rfl | rfl <;> simp [hs]
  have hchi : chi3 disc = -1 ∨ chi3 disc = 0 ∨ chi3 disc = 1 := chi3_vals disc
  have hd_chi : (3 : Int) ∣ (chi3 disc - (disc.val : Int)) := chi3_sub_val_dvd_three disc
  constructor
  · intro hd_mu
    have hdiff : (3 : Int) ∣ ((-1 : Int) ^ n * μ - chi3 disc) := by
      rcases hd_mu with ⟨k1, hk1⟩
      rcases hd_chi with ⟨k2, hk2⟩
      exact ⟨k1 - k2, by omega⟩
    have heq : (-1 : Int) ^ n * μ = chi3 disc :=
      (int_dvd_three_inj_pm1 hsign hchi).mp hdiff
    have hmul := congrArg ((-1 : Int) ^ n * ·) heq
    rw [← Int.mul_assoc, neg_one_pow_sq, Int.one_mul] at hmul
    exact hmul
  · intro hmu
    subst hmu
    rw [← Int.mul_assoc, neg_one_pow_sq, Int.one_mul]
    exact hd_chi

/-- Multiplicative compatibility of the `exp36` lossless identity under polynomial multiplication. -/
theorem exp36_mu_disc_prod_compat {μ1 μ2 : Int} {n1 n2 : Nat} {d1 d2 : Fin 3}
    (h1 : μ1 = (-1 : Int) ^ n1 * chi3 d1)
    (h2 : μ2 = (-1 : Int) ^ n2 * chi3 d2) :
    μ1 * μ2 = (-1 : Int) ^ (n1 + n2) * chi3 (d1 * d2) := by
  rw [h1, h2, chi3_mul, pow_add]
  ac_rfl

end OddQChar3DiagAndLatticeCert

/-! ### Axiom Audits (`propext`, `Classical.choice`, `Quot.sound` only, zero `sorry`) -/

#print axioms OddQChar3DiagAndLatticeCert.cube_add_eq
#print axioms OddQChar3DiagAndLatticeCert.char3_frobenius_add
#print axioms OddQChar3DiagAndLatticeCert.char3_frobenius_sub
#print axioms OddQChar3DiagAndLatticeCert.char3_cube_eq_iff_eq
#print axioms OddQChar3DiagAndLatticeCert.char3_cube_root_unique
#print axioms OddQChar3DiagAndLatticeCert.char3_cube_root_lattice_equiv
#print axioms OddQChar3DiagAndLatticeCert.char3_cube_root_lattice_sub_equiv
#print axioms OddQChar3DiagAndLatticeCert.char3_squarefree_dvd_lattice_equiv
#print axioms OddQChar3DiagAndLatticeCert.fin3_char_three
#print axioms OddQChar3DiagAndLatticeCert.fin3_cube_reduced
#print axioms OddQChar3DiagAndLatticeCert.fin3_cube_self
#print axioms OddQChar3DiagAndLatticeCert.fin3_cube_root_lattice_equiv

#print axioms OddQChar3DiagAndLatticeCert.char3_cross_modulus_eliminant_sub
#print axioms OddQChar3DiagAndLatticeCert.char3_cross_modulus_eliminant_monic
#print axioms OddQChar3DiagAndLatticeCert.char3_cross_modulus_dvd_eliminant
#print axioms OddQChar3DiagAndLatticeCert.char3_cross_modulus_deg_le_two_m
#print axioms OddQChar3DiagAndLatticeCert.char3_same_a1_diff_eq
#print axioms OddQChar3DiagAndLatticeCert.char3_same_a1_dvd_t_diff
#print axioms OddQChar3DiagAndLatticeCert.char3_same_a1_deg_le_m

#print axioms OddQChar3DiagAndLatticeCert.sumList_sq_eq_diag_add_off_nodup
#print axioms OddQChar3DiagAndLatticeCert.sumList_sq_eq_diag_add_two_strict
#print axioms OddQChar3DiagAndLatticeCert.sumFin_sq_eq_diag_add_off_fin
#print axioms OddQChar3DiagAndLatticeCert.frobSqList_sumList_eq_diag_add_off_nodup
#print axioms OddQChar3DiagAndLatticeCert.frobSqList_sumList_eq_diag_add_two_strict
#print axioms OddQChar3DiagAndLatticeCert.frobSqFin_sum_eq_diag_add_off_fin
#print axioms OddQChar3DiagAndLatticeCert.frobSqFin_sum_eq_diag_add_two_strict_fin
#print axioms OddQChar3DiagAndLatticeCert.diag_v0_vnz_split_fin
#print axioms OddQChar3DiagAndLatticeCert.sumFinNat_sq_eq_diag_add_off_fin
#print axioms OddQChar3DiagAndLatticeCert.frobSqFinNat_sum_eq_diag_add_off_fin
#print axioms OddQChar3DiagAndLatticeCert.diag_v0_vnz_split_fin_nat
#print axioms OddQChar3DiagAndLatticeCert.k1_half_closure_bound
#print axioms OddQChar3DiagAndLatticeCert.k1_half_closure_bound_int
#print axioms OddQChar3DiagAndLatticeCert.k1_half_closure_bound_rat
#print axioms OddQChar3DiagAndLatticeCert.k1_half_closure_bound_nat
#print axioms OddQChar3DiagAndLatticeCert.k1_cauchy_schwarz_D4_closure_fin
#print axioms OddQChar3DiagAndLatticeCert.k1_cauchy_schwarz_D4_closure_fin_int
#print axioms OddQChar3DiagAndLatticeCert.k1_cauchy_schwarz_D4_closure_fin_rat
#print axioms OddQChar3DiagAndLatticeCert.d4_v0_term_count
#print axioms OddQChar3DiagAndLatticeCert.d4_k1_cs_exponent

#print axioms OddQChar3DiagAndLatticeCert.chi3_zero
#print axioms OddQChar3DiagAndLatticeCert.chi3_one
#print axioms OddQChar3DiagAndLatticeCert.chi3_two
#print axioms OddQChar3DiagAndLatticeCert.chi3_vals
#print axioms OddQChar3DiagAndLatticeCert.chi3_neg
#print axioms OddQChar3DiagAndLatticeCert.chi3_sub_val_dvd_three
#print axioms OddQChar3DiagAndLatticeCert.chi3_emod_three
#print axioms OddQChar3DiagAndLatticeCert.chi3_mod_three_eq
#print axioms OddQChar3DiagAndLatticeCert.chi3_mul
#print axioms OddQChar3DiagAndLatticeCert.chi3_pow
#print axioms OddQChar3DiagAndLatticeCert.chi3_prodList
#print axioms OddQChar3DiagAndLatticeCert.int_dvd_three_inj_pm1
#print axioms OddQChar3DiagAndLatticeCert.exp36_mu_disc_mod3_iff
#print axioms OddQChar3DiagAndLatticeCert.exp36_mu_disc_prod_compat
