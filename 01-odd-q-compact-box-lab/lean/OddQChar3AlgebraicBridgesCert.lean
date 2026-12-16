/-
  OddQChar3AlgebraicBridgesCert.lean — Standalone Lean 4.36.0 Certificate
  Author: nap

  Pure-Lean algebraic and Cauchy-Schwarz bridge certificate for the odd-characteristic
  (and Char-3) compact-box exploration:
    1. Odd-Extension Parity Invariance (exp27):
       If `Odd r`, then `Odd (Nat.gcd d r)` and `(-1 : Int) ^ (Nat.gcd d r) = -1`,
       plus the irreducible-factor lift parity theorem for odd extensions.
    2. Universal Odd-q 50%-Fiber Product Identity (exp12):
       Over any commutative ring `R`, `(a + x * b) * (a - x * b) = a ^ 2 - x ^ 2 * b ^ 2`,
       formal polynomial even-odd split `f(T) * f(-T) = A(T^2)^2 - T^2 * B(T^2)^2`,
       mirror-shift `f + h = f(-T)` identity, and finite-sum Mobius / multiplicative
       fiber corollaries.
    3. Exact k = 1 Cauchy-Schwarz & Matrix-Trace Bound for T_avg (exp24):
       Over any linearly ordered commutative ring `R` (with explicit instances for
       `Int` and `Rat`) and any finite index sets `ι`, `κ` with distinguished row `s0`:
       `(sum_{j ∈ κ} T s0 j)^2 ≤ |κ| * sum_{j ∈ κ} (T s0 j)^2 ≤ |κ| * sum_{i ∈ ι, j ∈ κ} (T i j)^2`.
    4. Exact Vilenkin 2x2 Minor-to-Fourth-Moment Identity (exp23):
       Over any commutative ring `R` and any finite index sets `ι`, `κ`:
       `sum_{i1,i2 ∈ ι} sum_{j1,j2 ∈ κ} (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1)^2
         = 2 * ((sum_{i ∈ ι, j ∈ κ} (M i j)^2)^2 - sum_{j1,j2 ∈ κ} (sum_{i ∈ ι} M i j1 * M i j2)^2)`,
       plus the ordered strict-minor (`i1 < i2`, `j1 < j2`) corollary.
    5. Char-3 Frobenius-Cube Slot Linearization (exp20 / exp23 / S144):
       Over any commutative ring `R` with `(3 : R) = 0`:
       `(a + b)^3 = a^3 + b^3`, `(a + b + c)^3 = a^3 + b^3 + c^3`,
       `(a0 + T * a1 + T^2 * a2)^3 = a0^3 + T^3 * a1^3 + T^6 * a2^3`,
       plus finite-sum cube additivity and a concrete `Fin 3` witness.

  Zero Mathlib imports; pure Lean 4.36.0 core only.
-/

namespace OddQChar3AlgebraicBridgesCert

/-! ### Section 0: Self-Contained Ring, Order, & Finite-Index Sum Infrastructure -/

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

theorem sub_add_sub_cancel (a b c : R) : (a - b) + (b - c) = a - c := by
  rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.add_assoc,
    ← CommRing.add_assoc (-b) b (-c), CommRing.add_left_neg, CommRing.zero_add,
    ← CommRing.sub_eq_add_neg]

theorem sub_add_eq_add_sub (a b c : R) : (a - b) + c = (a + c) - b := by
  rw [CommRing.sub_eq_add_neg, add_right_comm, ← CommRing.sub_eq_add_neg]

theorem sub_sub_eq_sub_add (a b c : R) : a - b - c = a - (b + c) := by
  rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.add_assoc,
    ← neg_add, ← CommRing.sub_eq_add_neg]

theorem add_sub_assoc (a b c : R) : a + (b - c) = (a + b) - c := by
  rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.add_assoc]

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

theorem pow_mul (a : R) (m n : Nat) : a ^ (m * n) = (a ^ m) ^ n := by
  induction n with
  | zero => rw [Nat.mul_zero, CommRing.pow_zero, CommRing.pow_zero]
  | succ n ih =>
    rw [Nat.mul_succ, pow_add, ih, CommRing.pow_succ]

theorem mul_pow (a b : R) (n : Nat) : (a * b) ^ n = a ^ n * b ^ n := by
  induction n with
  | zero => rw [CommRing.pow_zero, CommRing.pow_zero, CommRing.pow_zero, mul_one]
  | succ n ih =>
    rw [CommRing.pow_succ, CommRing.pow_succ, CommRing.pow_succ, ih]
    calc
      a ^ n * b ^ n * (a * b) = a ^ n * (b ^ n * a) * b := by
        rw [CommRing.mul_assoc, CommRing.mul_assoc, CommRing.mul_assoc]
      _ = a ^ n * (a * b ^ n) * b := by rw [CommRing.mul_comm (b ^ n) a]
      _ = (a ^ n * a) * (b ^ n * b) := by
        rw [CommRing.mul_assoc, CommRing.mul_assoc, CommRing.mul_assoc]

theorem neg_sq (a : R) : (-a) ^ 2 = a ^ 2 := by
  rw [pow_two, pow_two, neg_mul_neg]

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

theorem two_mul_two : (4 : R) = (2 : R) * (2 : R) := by
  change (Nat.cast 4 : R) = (2 : R) * (2 : R)
  rw [CommRing.natCast_succ]
  have h3 : (Nat.cast 3 : R) = 1 + 1 + 1 := natCast_three
  rw [h3, natCast_two, right_distrib, CommRing.left_distrib, CommRing.one_mul]
  ac_rfl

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

end SumListLemmas

/-! ### Section 1: Odd-Extension Parity Invariance (`exp27`) -/

/-- Parity predicate on `Nat`: `n` is odd iff `∃ k, n = 2 * k + 1`. -/
def Odd (n : Nat) : Prop :=
  ∃ k : Nat, n = 2 * k + 1

theorem odd_iff_mod_two (n : Nat) : Odd n ↔ n % 2 = 1 := by
  constructor
  · rintro ⟨k, rfl⟩
    omega
  · intro h
    exact ⟨n / 2, by omega⟩

instance (n : Nat) : Decidable (Odd n) :=
  decidable_of_iff (n % 2 = 1) (odd_iff_mod_two n).symm

/-- Every divisor of an odd natural number is odd. -/
theorem odd_of_dvd_odd {a b : Nat} (hd : a ∣ b) (hb : Odd b) : Odd a := by
  rcases hd with ⟨c, hbc⟩
  rcases hb with ⟨k, hbk⟩
  rcases Nat.mod_two_eq_zero_or_one a with h0 | h1
  · have hmul : 2 * ((a / 2) * c) = 2 * k + 1 := by
      have ha : a = 2 * (a / 2) := by omega
      rw [← Nat.mul_assoc, ← ha, ← hbc, hbk]
    omega
  · exact ⟨a / 2, by omega⟩

/-- Theorem 1a (`exp27`): If `r` is odd, then `Nat.gcd d r` is odd for all `d`. -/
theorem odd_gcd_right (d r : Nat) (hr : Odd r) : Odd (Nat.gcd d r) :=
  odd_of_dvd_odd (Nat.gcd_dvd_right d r) hr

/-- Theorem 1b: For any odd natural `m`, `(-1 : Int) ^ m = -1`. -/
theorem neg_one_pow_odd (m : Nat) (hm : Odd m) : (-1 : Int) ^ m = -1 := by
  rcases hm with ⟨k, rfl⟩
  induction k with
  | zero => decide
  | succ k ih =>
    have hexp : 2 * (k + 1) + 1 = (2 * k + 1) + 1 + 1 := by omega
    rw [hexp, Int.pow_succ, Int.pow_succ, ih]
    decide

/-- Theorem 1 (`exp27` Odd-Extension Parity Invariance):
    If `r` is odd (`Odd r`), then `Nat.gcd d r` is odd and `(-1 : Int) ^ (Nat.gcd d r) = -1`. -/
theorem odd_extension_parity_invariance (d r : Nat) (hr : Odd r) :
    Odd (Nat.gcd d r) ∧ (-1 : Int) ^ (Nat.gcd d r) = -1 :=
  ⟨odd_gcd_right d r hr, neg_one_pow_odd (Nat.gcd d r) (odd_gcd_right d r hr)⟩

/-- `exp27` Irreducible-Factor Lift Corollary:
    Splitting a list of irreducibles of degrees `degs` over an odd-degree extension `F_{3^r}/F_3`
    preserves the total factor parity `(-1)^{sum gcd(d, r)} = (-1)^{|degs|}`. -/
theorem odd_extension_mobius_product_sign (degs : List Nat) (r : Nat) (hr : Odd r) :
    (-1 : Int) ^ (sumList degs (fun d => Nat.gcd d r)) = (-1 : Int) ^ degs.length := by
  induction degs with
  | nil => rfl
  | cons d ds ih =>
    change (-1 : Int) ^ (Nat.gcd d r + sumList ds (fun x => Nat.gcd x r)) =
      (-1 : Int) ^ (ds.length + 1)
    rw [pow_add, neg_one_pow_odd (Nat.gcd d r) (odd_gcd_right d r hr), ih,
      Int.pow_succ, Int.mul_comm]

/-- `exp27` Quadratic Character Invariance:
    For any `c ∈ {-1, 1}` and odd `r`, `c ^ r = c` (`χ_{3^r}|_{F_3^×} = χ_3^r = χ_3`). -/
theorem odd_extension_quad_char_invariance (r : Nat) (hr : Odd r) (c : Int)
    (hc : c = -1 ∨ c = 1) : c ^ r = c := by
  rcases hc with rfl | rfl
  · exact neg_one_pow_odd r hr
  · clear hr
    induction r with
    | zero => rfl
    | succ r ih => rw [Int.pow_succ, ih, Int.mul_one]

/-! ### Section 2: Universal Odd-`q` 50%-Fiber Product Identity (`exp12`) -/

/-- Theorem 2a (`exp12` Core Ring Identity):
    Over any commutative ring `R`, `(a + x * b) * (a - x * b) = a ^ 2 - x ^ 2 * b ^ 2`. -/
theorem fifty_pct_fiber_product {R : Type u} [CommRing R] (a b x : R) :
    (a + x * b) * (a - x * b) = a ^ 2 - x ^ 2 * b ^ 2 := by
  calc
    (a + x * b) * (a - x * b)
        = a * (a - x * b) + (x * b) * (a - x * b) := right_distrib a (x * b) (a - x * b)
    _ = (a * a - a * (x * b)) + ((x * b) * a - (x * b) * (x * b)) := by
        rw [mul_sub, mul_sub]
    _ = (a * a - a * (x * b)) + (a * (x * b) - (x * x) * (b * b)) := by
        have h1 : (x * b) * a = a * (x * b) := CommRing.mul_comm (x * b) a
        have h2 : (x * b) * (x * b) = (x * x) * (b * b) := by
          rw [CommRing.mul_assoc, ← CommRing.mul_assoc b x b, CommRing.mul_comm b x,
            CommRing.mul_assoc x b b, ← CommRing.mul_assoc]
        rw [h1, h2]
    _ = a * a - (x * x) * (b * b) := by
        rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.add_assoc,
          ← CommRing.add_assoc (-(a * (x * b))) (a * (x * b)) (-((x * x) * (b * b))),
          CommRing.add_left_neg, CommRing.zero_add, ← CommRing.sub_eq_add_neg]
    _ = a ^ 2 - x ^ 2 * b ^ 2 := by
        rw [pow_two a, pow_two x, pow_two b]

/-- `exp12` Mirror-Shift Identity (`B = -(1/2) * h_1` / `h = -2 * T * B`):
    Adding `-(x * (2 * b))` maps `a + x * b` identically to `a - x * b`. -/
theorem fifty_pct_mirror_shift {R : Type u} [CommRing R] (a b x : R) :
    (a + x * b) + -(x * ((2 : R) * b)) = a - x * b := by
  have h2 : x * ((2 : R) * b) = x * b + x * b := by
    rw [two_mul, CommRing.left_distrib]
  rw [h2, neg_add, CommRing.add_assoc, ← CommRing.add_assoc (x * b) (-(x * b)) (-(x * b)),
    add_right_neg, CommRing.zero_add, ← CommRing.sub_eq_add_neg]

/-- Horner polynomial evaluation over any commutative ring `R`. -/
def evalPoly {R : Type u} [CommRing R] (p : List R) (t : R) : R :=
  match p with
  | [] => 0
  | c :: cs => c + t * evalPoly cs t

/-- Even-indexed coefficients `A` of `f(T) = A(T^2) + T * B(T^2)`. -/
def evenPart {R : Type u} : List R → List R
  | [] => []
  | [a] => [a]
  | a :: _ :: cs => a :: evenPart cs

/-- Odd-indexed coefficients `B` of `f(T) = A(T^2) + T * B(T^2)`. -/
def oddPart {R : Type u} : List R → List R
  | [] => []
  | [_] => []
  | _ :: b :: cs => b :: oddPart cs

/-- Reconstruct `f(T) = A(T^2) + T * B(T^2)` from `(A, B)`. -/
def composeEvenOdd {R : Type u} [Zero R] : List R → List R → List R
  | [], [] => []
  | [], b :: bs => 0 :: b :: composeEvenOdd [] bs
  | a :: as, [] => a :: 0 :: composeEvenOdd as []
  | a :: as, b :: bs => a :: b :: composeEvenOdd as bs

theorem evalPoly_composeEvenOdd_pos {R : Type u} [CommRing R] (A B : List R) (t : R) :
    evalPoly (composeEvenOdd A B) t = evalPoly A (t ^ 2) + t * evalPoly B (t ^ 2) := by
  match A, B with
  | [], [] =>
    simp [composeEvenOdd, evalPoly, mul_zero, add_zero]
  | [], b :: bs =>
    have ih := evalPoly_composeEvenOdd_pos [] bs t
    simp only [composeEvenOdd, evalPoly] at ih ⊢
    rw [ih, CommRing.zero_add, pow_two]
    simp only [CommRing.zero_add, CommRing.left_distrib, CommRing.mul_assoc]
  | a :: as, [] =>
    have ih := evalPoly_composeEvenOdd_pos as [] t
    simp only [composeEvenOdd, evalPoly] at ih ⊢
    rw [ih, mul_zero, add_zero, CommRing.zero_add, pow_two]
    simp only [CommRing.mul_assoc, add_zero]
  | a :: as, b :: bs =>
    have ih := evalPoly_composeEvenOdd_pos as bs t
    simp only [composeEvenOdd, evalPoly] at ih ⊢
    rw [ih, pow_two]
    simp only [CommRing.left_distrib, CommRing.mul_assoc]
    ac_rfl

theorem evalPoly_composeEvenOdd_neg {R : Type u} [CommRing R] (A B : List R) (t : R) :
    evalPoly (composeEvenOdd A B) (-t) = evalPoly A (t ^ 2) - t * evalPoly B (t ^ 2) := by
  rw [evalPoly_composeEvenOdd_pos, neg_sq, neg_mul, ← CommRing.sub_eq_add_neg]

/-- Theorem 2b (`exp12` Polynomial 50%-Fiber Product Identity):
    For `f(T) = A(T^2) + T * B(T^2)`, `f(t) * f(-t) = A(t^2)^2 - t^2 * B(t^2)^2`. -/
theorem poly_even_odd_fiber_product {R : Type u} [CommRing R] (A B : List R) (t : R) :
    evalPoly (composeEvenOdd A B) t * evalPoly (composeEvenOdd A B) (-t) =
      (evalPoly A (t ^ 2)) ^ 2 - t ^ 2 * (evalPoly B (t ^ 2)) ^ 2 := by
  rw [evalPoly_composeEvenOdd_pos, evalPoly_composeEvenOdd_neg]
  exact fifty_pct_fiber_product (evalPoly A (t ^ 2)) (evalPoly B (t ^ 2)) t

theorem evalPoly_even_odd_split {R : Type u} [CommRing R] (f : List R) (t : R) :
    evalPoly f t = evalPoly (evenPart f) (t ^ 2) + t * evalPoly (oddPart f) (t ^ 2) := by
  match f with
  | [] =>
    simp [evenPart, oddPart, evalPoly, mul_zero, add_zero]
  | [a] =>
    simp [evenPart, oddPart, evalPoly, mul_zero, add_zero]
  | a :: b :: cs =>
    have ih := evalPoly_even_odd_split cs t
    simp only [evenPart, oddPart, evalPoly] at ih ⊢
    rw [ih, pow_two]
    simp only [CommRing.left_distrib, CommRing.mul_assoc]
    ac_rfl

theorem evalPoly_even_odd_split_neg {R : Type u} [CommRing R] (f : List R) (t : R) :
    evalPoly f (-t) = evalPoly (evenPart f) (t ^ 2) - t * evalPoly (oddPart f) (t ^ 2) := by
  rw [evalPoly_even_odd_split, neg_sq, neg_mul, ← CommRing.sub_eq_add_neg]

theorem poly_split_fiber_product {R : Type u} [CommRing R] (f : List R) (t : R) :
    evalPoly f t * evalPoly f (-t) =
      (evalPoly (evenPart f) (t ^ 2)) ^ 2 - t ^ 2 * (evalPoly (oddPart f) (t ^ 2)) ^ 2 := by
  rw [evalPoly_even_odd_split, evalPoly_even_odd_split_neg]
  exact fifty_pct_fiber_product (evalPoly (evenPart f) (t ^ 2)) (evalPoly (oddPart f) (t ^ 2)) t

theorem evalPoly_composeEvenOdd_roundtrip {R : Type u} [CommRing R] (f : List R) (t : R) :
    evalPoly (composeEvenOdd (evenPart f) (oddPart f)) t = evalPoly f t := by
  rw [evalPoly_composeEvenOdd_pos, ← evalPoly_even_odd_split]

/-- Theorem 2c (`exp12` Finite-Sum Multiplicative Fiber Bridge):
    Given a finite family `(a_i, b_i)` and a function `μ : R → S` multiplicative on
    `(a_i + x * b_i, a_i - x * b_i)`, the weighted finite sum of `μ(a_i^2 - x^2 * b_i^2)`
    equals the weighted finite sum of `μ(a_i + x * b_i) * μ(a_i - x * b_i)`. -/
theorem fiber_multiplicative_sum_bridge {ι : Type u} {R : Type v} {S : Type w}
    [CommRing R] [CommRing S] (xs : List ι) (w : ι → S) (a b : ι → R) (x : R) (μ : R → S)
    (hmult : ∀ i ∈ xs, μ ((a i + x * b i) * (a i - x * b i)) = μ (a i + x * b i) * μ (a i - x * b i)) :
    sumList xs (fun i => w i * μ ((a i) ^ 2 - x ^ 2 * (b i) ^ 2)) =
      sumList xs (fun i => w i * (μ (a i + x * b i) * μ (a i - x * b i))) := by
  apply sumList_congr
  intro i hi
  rw [← fifty_pct_fiber_product (a i) (b i) x, hmult i hi]

/-- Polynomial specialization of `fiber_multiplicative_sum_bridge` for `f_i(T) f_i(-T) = A_i(T^2)^2 - T^2 B_i(T^2)^2`. -/
theorem poly_fiber_multiplicative_sum_bridge {ι : Type u} {R : Type v} {S : Type w}
    [CommRing R] [CommRing S] (xs : List ι) (w : ι → S) (f : ι → List R) (t : R) (μ : R → S)
    (hmult : ∀ i ∈ xs, μ (evalPoly (f i) t * evalPoly (f i) (-t)) =
      μ (evalPoly (f i) t) * μ (evalPoly (f i) (-t))) :
    sumList xs (fun i => w i * μ ((evalPoly (evenPart (f i)) (t ^ 2)) ^ 2 -
        t ^ 2 * (evalPoly (oddPart (f i)) (t ^ 2)) ^ 2)) =
      sumList xs (fun i => w i * (μ (evalPoly (f i) t) * μ (evalPoly (f i) (-t)))) := by
  apply sumList_congr
  intro i hi
  rw [← poly_split_fiber_product (f i) t, hmult i hi]

/-- `exp12` Mirror-Shift Mobius Square-Sum Corollary:
    When `μ` is sign-invariant under `x ↦ -x` (`μ(f(-T)) = μ(f(T))`) and multiplicative on the
    pair `(f(T), f(-T))`, the 50%-fiber mirror correlation equals `∑ w_i * μ(f_i)^2` (≥ 0 if `w_i ≥ 0`). -/
theorem fiber_mirror_shift_mobius_sq_sum {ι : Type u} {R : Type v} {S : Type w}
    [CommRing R] [LinearOrderedCommRing S] (xs : List ι) (w : ι → S) (a b : ι → R) (x : R)
    (μ : R → S) (hw : ∀ i ∈ xs, 0 ≤ w i)
    (hmult : ∀ i ∈ xs, μ ((a i + x * b i) * (a i - x * b i)) = μ (a i + x * b i) * μ (a i - x * b i))
    (hsym : ∀ i ∈ xs, μ (a i - x * b i) = μ (a i + x * b i)) :
    sumList xs (fun i => w i * μ ((a i) ^ 2 - x ^ 2 * (b i) ^ 2)) =
        sumList xs (fun i => w i * (μ (a i + x * b i)) ^ 2) ∧
      0 ≤ sumList xs (fun i => w i * μ ((a i) ^ 2 - x ^ 2 * (b i) ^ 2)) := by
  have heq :
      sumList xs (fun i => w i * μ ((a i) ^ 2 - x ^ 2 * (b i) ^ 2)) =
        sumList xs (fun i => w i * (μ (a i + x * b i)) ^ 2) := by
    rw [fiber_multiplicative_sum_bridge xs w a b x μ hmult]
    apply sumList_congr
    intro i hi
    rw [hsym i hi, ← pow_two]
  refine ⟨heq, ?_⟩
  rw [heq]
  apply sumList_nonneg
  intro i hi
  exact LinearOrderedCommRing.mul_nonneg (hw i hi) (sq_nonneg _)

/-- `exp12` Irreducible-Factor Parity Bridge:
    Each even irreducible factor `E_j(T^2)` splits over `F_q[T]` into `1` factor if `χ_j = -1`
    and `2` conjugate factors if `χ_j = 1`, contributing `χ_j` to `μ_T(f)` while disappearing
    as `E_j(U)^2` from `μ_U(G_mon / E^2)`. -/
theorem exp12_even_factor_parity (evenSigns : List Int)
    (hsigns : ∀ s ∈ evenSigns, s = -1 ∨ s = 1) :
    (-1 : Int) ^ (sumList evenSigns (fun s => if s = -1 then 1 else 2)) =
      prodList evenSigns (fun s => s) := by
  induction evenSigns with
  | nil => rfl
  | cons s ss ih =>
    have hs : s = -1 ∨ s = 1 := hsigns s (List.Mem.head ss)
    have hss : ∀ x ∈ ss, x = -1 ∨ x = 1 := fun x hx => hsigns x (List.Mem.tail s hx)
    change (-1 : Int) ^ ((if s = -1 then 1 else 2) +
        sumList ss (fun x => if x = -1 then 1 else 2)) =
      s * prodList ss (fun x => x)
    rw [pow_add, ih hss]
    rcases hs with rfl | rfl
    · simp
    · simp

/-- `exp12` Finite-Sum Half-Degree Mobius Fiber Bridge:
    Summing over any finite fiber `xs` of polynomials with squarefree masks `sqf i`,
    `T`-divisibility `a0 i`, conjugate-pair count `kconj i`, and even factors `evenSigns i`,
    the full-degree Mobius sum equals the `exp12` half-degree sum
    `∑_{i ∈ xs} (if sqf i then (prod evenSigns i) * μ_half(i) else 0)`. -/
theorem exp12_finite_fiber_mobius_sum {ι : Type u} (xs : List ι)
    (sqf : ι → Bool) (a0 kconj : ι → Nat) (evenSigns : ι → List Int)
    (hsigns : ∀ i ∈ xs, ∀ s ∈ evenSigns i, s = -1 ∨ s = 1) :
    sumList xs (fun i =>
      if sqf i then
        (-1 : Int) ^ (a0 i + kconj i + sumList (evenSigns i) (fun s => if s = -1 then 1 else 2))
      else 0) =
    sumList xs (fun i =>
      if sqf i then
        prodList (evenSigns i) (fun s => s) * (-1 : Int) ^ (a0 i + kconj i)
      else 0) := by
  apply sumList_congr
  intro i hi
  cases sqf i
  · rfl
  · simp only [ite_true]
    rw [pow_add, exp12_even_factor_parity (evenSigns i) (hsigns i hi), Int.mul_comm]

theorem fiber_multiplicative_sumFin_bridge {ι : Type u} {R : Type v} {S : Type w}
    [CommRing R] [CommRing S] [FinIndex ι] (w : ι → S) (a b : ι → R) (x : R) (μ : R → S)
    (hmult : ∀ i : ι, μ ((a i + x * b i) * (a i - x * b i)) = μ (a i + x * b i) * μ (a i - x * b i)) :
    sumFin (fun i => w i * μ ((a i) ^ 2 - x ^ 2 * (b i) ^ 2)) =
      sumFin (fun i => w i * (μ (a i + x * b i) * μ (a i - x * b i))) :=
  fiber_multiplicative_sum_bridge (FinIndex.elems (α := ι)) w a b x μ (fun i _ => hmult i)

theorem exp12_finite_fiber_mobius_sumFin {ι : Type u} [FinIndex ι]
    (sqf : ι → Bool) (a0 kconj : ι → Nat) (evenSigns : ι → List Int)
    (hsigns : ∀ i : ι, ∀ s ∈ evenSigns i, s = -1 ∨ s = 1) :
    sumFin (fun i =>
      if sqf i then
        (-1 : Int) ^ (a0 i + kconj i + sumList (evenSigns i) (fun s => if s = -1 then 1 else 2))
      else 0) =
    sumFin (fun i =>
      if sqf i then
        prodList (evenSigns i) (fun s => s) * (-1 : Int) ^ (a0 i + kconj i)
      else 0) :=
  exp12_finite_fiber_mobius_sum (FinIndex.elems (α := ι)) sqf a0 kconj evenSigns
    (fun i _ => hsigns i)

/-! ### Section 3: Exact `k = 1` Cauchy–Schwarz & Matrix-Trace Bound for `T_avg` (`exp24`) -/

/-- Upper-triangular sum of squared differences `∑_{a < b} (f a - f b)^2`. -/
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

/-- Exact Lagrange-type algebraic gap for Cauchy–Schwarz (`cols.length * ∑ f^2 - (∑ f)^2 = ∑_{a<b} (f a - f b)^2`). -/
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
      simp only [CommRing.sub_eq_add_neg, neg_add]
      have hre : (n * (f a) ^ 2 + n * Q) + ((f a) ^ 2 + Q) +
            (-((f a) ^ 2) + -(S ^ 2) + -((2 : R) * (f a * S))) =
          (n * (f a) ^ 2 + Q + -((2 : R) * (f a * S))) + (n * Q + -(S ^ 2)) +
            ((f a) ^ 2 + -((f a) ^ 2)) := by ac_rfl
      rw [hre, add_right_neg, add_zero]
    change ((as.length + 1 : Nat) : R) * ((f a) ^ 2 + Q) - (f a + S) ^ 2 =
      sumList as (fun x => (f a - f x) ^ 2) + sumUpperSqDiff f as
    rw [hstep, sumList_sq_diff, ih]

/-- General list-based Cauchy–Schwarz bound: `(∑ f)^2 ≤ |cols| * ∑ f^2`. -/
theorem cauchy_schwarz_sumList_one {κ : Type u} {R : Type v} [LinearOrderedCommRing R]
    (cols : List κ) (f : κ → R) :
    (sumList cols f) ^ 2 ≤ (cols.length : R) * sumList cols (fun j => (f j) ^ 2) := by
  apply le_of_sub_nonneg
  rw [cauchy_schwarz_gap_eq]
  exact sumUpperSqDiff_nonneg cols f

/-- Distinguished-row trace bound: `∑_{j} T_{s0, j}^2 ≤ ∑_{i, j} T_{i, j}^2`. -/
theorem row_sq_sum_le_frob_sq {ι : Type u} {κ : Type v} {R : Type w} [LinearOrderedCommRing R]
    (rows : List ι) (cols : List κ) (T : ι → κ → R) {s0 : ι} (hs0 : s0 ∈ rows) :
    sumList cols (fun j => (T s0 j) ^ 2) ≤
      sumList rows (fun i => sumList cols (fun j => (T i j) ^ 2)) := by
  apply mem_le_sumList hs0
  intro i _
  exact sumList_nonneg cols _ (fun _ _ => sq_nonneg _)

/-- Theorem 3a (`exp24` General List-Index `k = 1` Cauchy–Schwarz & Matrix-Trace Bound):
    For any linearly ordered commutative ring `R`, finite lists `rows`, `cols`, and `s0 ∈ rows`:
    `(∑_{j ∈ cols} T_{s0, j})^2 ≤ |cols| * ∑_{j ∈ cols} T_{s0, j}^2 ≤ |cols| * ∑_{i ∈ rows, j ∈ cols} T_{i, j}^2`. -/
theorem k1_cauchy_schwarz_trace_bound_list {ι : Type u} {κ : Type v} {R : Type w}
    [LinearOrderedCommRing R] (rows : List ι) (cols : List κ) (T : ι → κ → R)
    {s0 : ι} (hs0 : s0 ∈ rows) :
    (sumList cols (fun j => T s0 j)) ^ 2 ≤
        (cols.length : R) * sumList cols (fun j => (T s0 j) ^ 2) ∧
      (cols.length : R) * sumList cols (fun j => (T s0 j) ^ 2) ≤
        (cols.length : R) * sumList rows (fun i => sumList cols (fun j => (T i j) ^ 2)) := by
  refine ⟨cauchy_schwarz_sumList_one cols (fun j => T s0 j), ?_⟩
  apply mul_le_mul_of_nonneg_left (row_sq_sum_le_frob_sq rows cols T hs0)
  have hlen : sumList cols (fun _ => (1 : R)) = (cols.length : R) := by
    rw [sumList_const, mul_one]
  rw [← hlen]
  exact sumList_nonneg cols _ (fun _ _ => by
    have h1 : (0 : R) ≤ (1 : R) ^ 2 := sq_nonneg (1 : R)
    rwa [pow_two, CommRing.one_mul] at h1)

/-- Theorem 3b (`exp24` Finite-Index `k = 1` Cauchy–Schwarz & Matrix-Trace Bound):
    Over any linearly ordered commutative ring `R` and any finite index types `ι`, `κ` with
    distinguished row `s0 : ι`, proves `||T_avg||_F^2` bounds `|Σ_2^{global}|^2` at `k = 1`. -/
theorem k1_cauchy_schwarz_trace_bound {ι : Type u} {κ : Type v} {R : Type w}
    [LinearOrderedCommRing R] [FinIndex ι] [FinIndex κ] (T : ι → κ → R) (s0 : ι) :
    (sumFin (fun j => T s0 j)) ^ 2 ≤
        (FinIndex.card κ : R) * sumFin (fun j => (T s0 j) ^ 2) ∧
      (FinIndex.card κ : R) * sumFin (fun j => (T s0 j) ^ 2) ≤
        (FinIndex.card κ : R) * sumFin (fun i => sumFin (fun j => (T i j) ^ 2)) :=
  k1_cauchy_schwarz_trace_bound_list (FinIndex.elems (α := ι)) (FinIndex.elems (α := κ)) T
    (FinIndex.mem_elems s0)

/-- Theorem 3c (`exp24` Explicit `Int` Specialization). -/
theorem k1_cauchy_schwarz_trace_bound_int {ι : Type u} {κ : Type v}
    [FinIndex ι] [FinIndex κ] (T : ι → κ → Int) (s0 : ι) :
    (sumFin (fun j => T s0 j)) ^ 2 ≤
        (FinIndex.card κ : Int) * sumFin (fun j => (T s0 j) ^ 2) ∧
      (FinIndex.card κ : Int) * sumFin (fun j => (T s0 j) ^ 2) ≤
        (FinIndex.card κ : Int) * sumFin (fun i => sumFin (fun j => (T i j) ^ 2)) :=
  k1_cauchy_schwarz_trace_bound T s0

/-- Theorem 3d (`exp24` Explicit `Rat` Specialization). -/
theorem k1_cauchy_schwarz_trace_bound_rat {ι : Type u} {κ : Type v}
    [FinIndex ι] [FinIndex κ] (T : ι → κ → Rat) (s0 : ι) :
    (sumFin (fun j => T s0 j)) ^ 2 ≤
        (FinIndex.card κ : Rat) * sumFin (fun j => (T s0 j) ^ 2) ∧
      (FinIndex.card κ : Rat) * sumFin (fun j => (T s0 j) ^ 2) ≤
        (FinIndex.card κ : Rat) * sumFin (fun i => sumFin (fun j => (T i j) ^ 2)) :=
  k1_cauchy_schwarz_trace_bound T s0

/-- Theorem 3e (`exp24` Concrete `Fin r × Fin c` Matrix Specialization). -/
theorem k1_cauchy_schwarz_trace_bound_fin {R : Type u} [LinearOrderedCommRing R]
    {r c : Nat} (T : Fin r → Fin c → R) (s0 : Fin r) :
    (sumFin (fun j => T s0 j)) ^ 2 ≤
        (c : R) * sumFin (fun j => (T s0 j) ^ 2) ∧
      (c : R) * sumFin (fun j => (T s0 j) ^ 2) ≤
        (c : R) * sumFin (fun i => sumFin (fun j => (T i j) ^ 2)) := by
  have h := k1_cauchy_schwarz_trace_bound T s0
  rwa [finIndex_card_fin c] at h

/-- End-to-end `k = 1` Frobenius bound `|Σ_2^{global}|^2 ≤ |κ| * ||T_avg||_F^2`. -/
theorem k1_sigma2_le_frob_bound {ι : Type u} {κ : Type v} {R : Type w}
    [LinearOrderedCommRing R] [FinIndex ι] [FinIndex κ] (T : ι → κ → R) (s0 : ι) :
    (sumFin (fun j => T s0 j)) ^ 2 ≤
      (FinIndex.card κ : R) * sumFin (fun i => sumFin (fun j => (T i j) ^ 2)) := by
  have h := k1_cauchy_schwarz_trace_bound T s0
  exact LinearOrderedCommRing.le_trans h.1 h.2

/-! ### Section 4: Exact Vilenkin `2 × 2` Minor-to-Fourth-Moment Identity (`exp23`) -/

private theorem minor_sq_expand {R : Type u} [CommRing R] (a b c d : R) :
    (a * d - b * c) ^ 2 =
      ((a ^ 2 * d ^ 2) + (b ^ 2 * c ^ 2)) - (2 : R) * ((a * b) * (c * d)) := by
  rw [sub_sq_eq, mul_pow, mul_pow]
  congr 1
  have hmul : (a * d) * (b * c) = (a * b) * (c * d) := by
    rw [CommRing.mul_assoc, ← CommRing.mul_assoc d b c, CommRing.mul_comm d b,
      CommRing.mul_assoc b d c, CommRing.mul_comm d c, ← CommRing.mul_assoc]
  rw [hmul]

/-- Theorem 4a (`exp23` Exact Vilenkin `2 × 2` Minor-to-Fourth-Moment Identity on Arbitrary Lists):
    Over any commutative ring `R` and any finite lists `rows`, `cols`:
    `∑_{i1,i2} ∑_{j1,j2} (M_{i1 j1} M_{i2 j2} - M_{i1 j2} M_{i2 j1})^2
      = 2 * ((∑_{i,j} M_{i j}^2)^2 - ∑_{j1,j2} (∑_i M_{i j1} M_{i j2})^2)`. -/
theorem vilenkin_minor_fourth_moment_list {ι : Type u} {κ : Type v} {R : Type w} [CommRing R]
    (rows : List ι) (cols : List κ) (M : ι → κ → R) :
    sumList rows (fun i1 => sumList rows (fun i2 =>
      sumList cols (fun j1 => sumList cols (fun j2 =>
        (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2)))) =
    (2 : R) * ((sumList rows (fun i => sumList cols (fun j => (M i j) ^ 2))) ^ 2 -
      sumList cols (fun j1 => sumList cols (fun j2 =>
        (sumList rows (fun i => M i j1 * M i j2)) ^ 2))) := by
  let FrobSq : R := sumList rows (fun i => sumList cols (fun j => (M i j) ^ 2))
  let Tr2 : R := sumList cols (fun j1 => sumList cols (fun j2 =>
    (sumList rows (fun i => M i j1 * M i j2)) ^ 2))
  have hexpand :
      sumList rows (fun i1 => sumList rows (fun i2 =>
        sumList cols (fun j1 => sumList cols (fun j2 =>
          (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2)))) =
      (sumList rows (fun i1 => sumList rows (fun i2 =>
        sumList cols (fun j1 => sumList cols (fun j2 => (M i1 j1) ^ 2 * (M i2 j2) ^ 2)))) +
       sumList rows (fun i1 => sumList rows (fun i2 =>
        sumList cols (fun j1 => sumList cols (fun j2 => (M i1 j2) ^ 2 * (M i2 j1) ^ 2))))) -
      (2 : R) * sumList rows (fun i1 => sumList rows (fun i2 =>
        sumList cols (fun j1 => sumList cols (fun j2 =>
          (M i1 j1 * M i1 j2) * (M i2 j1 * M i2 j2))))) := by
    have h0 :
        sumList rows (fun i1 => sumList rows (fun i2 =>
          sumList cols (fun j1 => sumList cols (fun j2 =>
            (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2)))) =
        sumList rows (fun i1 => sumList rows (fun i2 =>
          sumList cols (fun j1 => sumList cols (fun j2 =>
            ((M i1 j1) ^ 2 * (M i2 j2) ^ 2 + (M i1 j2) ^ 2 * (M i2 j1) ^ 2) -
              (2 : R) * ((M i1 j1 * M i1 j2) * (M i2 j1 * M i2 j2)))))) :=
      sumList_congr (fun i1 _ => sumList_congr (fun i2 _ =>
        sumList_congr (fun j1 _ => sumList_congr (fun j2 _ => minor_sq_expand _ _ _ _))))
    rw [h0]
    simp only [sumList_sub, sumList_add, sumList_mul_left]
  have hT1 :
      sumList rows (fun i1 => sumList rows (fun i2 =>
        sumList cols (fun j1 => sumList cols (fun j2 => (M i1 j1) ^ 2 * (M i2 j2) ^ 2)))) =
        FrobSq ^ 2 := by
    have hc :
        sumList rows (fun i1 => sumList rows (fun i2 =>
          sumList cols (fun j1 => sumList cols (fun j2 => (M i1 j1) ^ 2 * (M i2 j2) ^ 2)))) =
        sumList rows (fun i1 => sumList cols (fun j1 =>
          sumList rows (fun i2 => sumList cols (fun j2 => (M i1 j1) ^ 2 * (M i2 j2) ^ 2)))) := by
      apply sumList_congr
      intro i1 _
      exact sumList_comm rows cols (fun i2 j1 => sumList cols (fun j2 => (M i1 j1) ^ 2 * (M i2 j2) ^ 2))
    rw [hc]
    have hsep :
        sumList rows (fun i1 => sumList cols (fun j1 =>
          sumList rows (fun i2 => sumList cols (fun j2 => (M i1 j1) ^ 2 * (M i2 j2) ^ 2)))) =
        sumList rows (fun i1 => sumList cols (fun j1 => (M i1 j1) ^ 2 * FrobSq)) := by
      apply sumList_congr
      intro i1 _
      apply sumList_congr
      intro j1 _
      have hm : sumList rows (fun i2 => sumList cols (fun j2 => (M i1 j1) ^ 2 * (M i2 j2) ^ 2)) =
          sumList rows (fun i2 => (M i1 j1) ^ 2 * sumList cols (fun j2 => (M i2 j2) ^ 2)) :=
        sumList_congr (fun i2 _ => sumList_mul_left cols _ _)
      rw [hm, sumList_mul_left]
    rw [hsep, sumList_congr (fun i1 _ => sumList_mul_right cols _ _), sumList_mul_right]
    change FrobSq * FrobSq = FrobSq ^ 2
    rw [pow_two]
  have hT2 :
      sumList rows (fun i1 => sumList rows (fun i2 =>
        sumList cols (fun j1 => sumList cols (fun j2 => (M i1 j2) ^ 2 * (M i2 j1) ^ 2)))) =
        FrobSq ^ 2 := by
    have hswap :
        sumList rows (fun i1 => sumList rows (fun i2 =>
          sumList cols (fun j1 => sumList cols (fun j2 => (M i1 j2) ^ 2 * (M i2 j1) ^ 2)))) =
        sumList rows (fun i1 => sumList rows (fun i2 =>
          sumList cols (fun j2 => sumList cols (fun j1 => (M i1 j2) ^ 2 * (M i2 j1) ^ 2)))) := by
      apply sumList_congr
      intro i1 _
      apply sumList_congr
      intro i2 _
      exact sumList_comm cols cols (fun j1 j2 => (M i1 j2) ^ 2 * (M i2 j1) ^ 2)
    rw [hswap]
    exact hT1
  have hT3 :
      sumList rows (fun i1 => sumList rows (fun i2 =>
        sumList cols (fun j1 => sumList cols (fun j2 =>
          (M i1 j1 * M i1 j2) * (M i2 j1 * M i2 j2))))) = Tr2 := by
    have hc1 :
        sumList rows (fun i1 => sumList rows (fun i2 =>
          sumList cols (fun j1 => sumList cols (fun j2 =>
            (M i1 j1 * M i1 j2) * (M i2 j1 * M i2 j2))))) =
        sumList rows (fun i1 => sumList cols (fun j1 =>
          sumList cols (fun j2 => sumList rows (fun i2 =>
            (M i1 j1 * M i1 j2) * (M i2 j1 * M i2 j2))))) := by
      apply sumList_congr
      intro i1 _
      rw [sumList_comm rows cols (fun i2 j1 => sumList cols (fun j2 => (M i1 j1 * M i1 j2) * (M i2 j1 * M i2 j2)))]
      apply sumList_congr
      intro j1 _
      exact sumList_comm rows cols (fun i2 j2 => (M i1 j1 * M i1 j2) * (M i2 j1 * M i2 j2))
    rw [hc1, sumList_comm rows cols]
    apply sumList_congr
    intro j1 _
    rw [sumList_comm rows cols]
    apply sumList_congr
    intro j2 _
    rw [← sumList_mul_sumList, pow_two]
  rw [hexpand, hT1, hT2, hT3]
  change (FrobSq ^ 2 + FrobSq ^ 2) - (2 : R) * Tr2 = (2 : R) * (FrobSq ^ 2 - Tr2)
  rw [← two_mul (FrobSq ^ 2), mul_sub]

/-- Theorem 4b (`exp23` Exact Vilenkin `2 × 2` Minor-to-Fourth-Moment Identity over Finite Index Sets):
    Over any commutative ring `R` and any finite index sets `ι`, `κ`. -/
theorem vilenkin_minor_fourth_moment {ι : Type u} {κ : Type v} {R : Type w}
    [CommRing R] [FinIndex ι] [FinIndex κ] (M : ι → κ → R) :
    sumFin (fun i1 => sumFin (fun i2 =>
      sumFin (fun j1 => sumFin (fun j2 =>
        (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2)))) =
    (2 : R) * ((sumFin (fun i => sumFin (fun j => (M i j) ^ 2))) ^ 2 -
      sumFin (fun j1 => sumFin (fun j2 =>
        (sumFin (fun i => M i j1 * M i j2)) ^ 2))) :=
  vilenkin_minor_fourth_moment_list FinIndex.elems FinIndex.elems M

/-- Ordered strict-pair sum `∑_{a < b in xs} g a b`. -/
def sumStrictPairs {α : Type u} {R : Type v} [Add R] [Zero R]
    (xs : List α) (g : α → α → R) : R :=
  match xs with
  | [] => 0
  | a :: as => sumList as (fun b => g a b) + sumStrictPairs as g

theorem sumList_pair_eq_two_mul_strict {α : Type u} {R : Type v} [CommRing R]
    (xs : List α) (g : α → α → R)
    (hdiag : ∀ x, g x x = 0) (hsym : ∀ x y, g x y = g y x) :
    sumList xs (fun x => sumList xs (fun y => g x y)) =
      (2 : R) * sumStrictPairs xs g := by
  induction xs with
  | nil =>
    change 0 = (2 : R) * 0
    rw [mul_zero]
  | cons a as ih =>
    change (g a a + sumList as (fun y => g a y)) +
        sumList as (fun x => g x a + sumList as (fun y => g x y)) =
      (2 : R) * (sumList as (fun b => g a b) + sumStrictPairs as g)
    rw [hdiag a, CommRing.zero_add, sumList_add,
      sumList_congr (fun x _ => hsym x a), ih,
      CommRing.left_distrib, two_mul (sumList as (fun b => g a b)), CommRing.add_assoc]

/-- `exp23` Strict `2 × 2` Minor Identity (`i1 < i2`, `j1 < j2` over any `CommRing R`):
    `4 * ∑_{i1 < i2} ∑_{j1 < j2} det^2 = 2 * (||M||_F^4 - Tr((M^T M)^2))`. -/
theorem vilenkin_strict_minor_fourth_moment_list {ι : Type u} {κ : Type v} {R : Type w}
    [CommRing R] (rows : List ι) (cols : List κ) (M : ι → κ → R) :
    (4 : R) * sumStrictPairs rows (fun i1 i2 =>
      sumStrictPairs cols (fun j1 j2 =>
        (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2)) =
    (2 : R) * ((sumList rows (fun i => sumList cols (fun j => (M i j) ^ 2))) ^ 2 -
      sumList cols (fun j1 => sumList cols (fun j2 =>
        (sumList rows (fun i => M i j1 * M i j2)) ^ 2))) := by
  have hcol : ∀ i1 i2,
      sumList cols (fun j1 => sumList cols (fun j2 =>
        (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2)) =
      (2 : R) * sumStrictPairs cols (fun j1 j2 =>
        (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2) := by
    intro i1 i2
    apply sumList_pair_eq_two_mul_strict
    · intro j
      rw [CommRing.mul_comm (M i1 j) (M i2 j), sub_self, pow_two, mul_zero]
    · intro j1 j2
      have hneg : M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1 =
          -(M i1 j2 * M i2 j1 - M i1 j1 * M i2 j2) := by
        rw [neg_sub]
      rw [hneg, neg_sq]
  have hrow :
      sumList rows (fun i1 => sumList rows (fun i2 =>
        sumList cols (fun j1 => sumList cols (fun j2 =>
          (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2)))) =
      (2 : R) * sumStrictPairs rows (fun i1 i2 =>
        (2 : R) * sumStrictPairs cols (fun j1 j2 =>
          (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2)) := by
    rw [sumList_congr (fun i1 _ => sumList_congr (fun i2 _ => hcol i1 i2))]
    apply sumList_pair_eq_two_mul_strict
    · intro i
      have hzero : sumStrictPairs cols (fun j1 j2 =>
          (M i j1 * M i j2 - M i j2 * M i j1) ^ 2) = 0 := by
        clear hcol
        induction cols with
        | nil => rfl
        | cons a as ihc =>
          change sumList as (fun b => (M i a * M i b - M i b * M i a) ^ 2) +
              sumStrictPairs as (fun j1 j2 => (M i j1 * M i j2 - M i j2 * M i j1) ^ 2) = 0
          rw [ihc, add_zero]
          apply sumList_congr _ |>.trans (sumList_zero as)
          intro b _
          rw [CommRing.mul_comm (M i a) (M i b), sub_self, pow_two, mul_zero]
      rw [hzero, mul_zero]
    · intro i1 i2
      congr 1
      clear hcol
      induction cols with
      | nil => rfl
      | cons a as ihc =>
        change sumList as (fun b => (M i1 a * M i2 b - M i1 b * M i2 a) ^ 2) +
            sumStrictPairs as (fun j1 j2 => (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2) =
          sumList as (fun b => (M i2 a * M i1 b - M i2 b * M i1 a) ^ 2) +
            sumStrictPairs as (fun j1 j2 => (M i2 j1 * M i1 j2 - M i2 j2 * M i1 j1) ^ 2)
        rw [ihc]
        congr 1
        apply sumList_congr
        intro b _
        have hneg : M i1 a * M i2 b - M i1 b * M i2 a =
            -(M i2 a * M i1 b - M i2 b * M i1 a) := by
          rw [neg_sub, CommRing.mul_comm (M i2 a) (M i1 b),
            CommRing.mul_comm (M i2 b) (M i1 a)]
        rw [hneg, neg_sq]
  have hfactor :
      sumStrictPairs rows (fun i1 i2 =>
        (2 : R) * sumStrictPairs cols (fun j1 j2 =>
          (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2)) =
      (2 : R) * sumStrictPairs rows (fun i1 i2 =>
        sumStrictPairs cols (fun j1 j2 =>
          (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2)) := by
    clear hrow hcol
    induction rows with
    | nil =>
      change 0 = (2 : R) * 0
      rw [mul_zero]
    | cons a as ihr =>
      change sumList as (fun b => (2 : R) * sumStrictPairs cols (fun j1 j2 =>
          (M a j1 * M b j2 - M a j2 * M b j1) ^ 2)) + _ =
        (2 : R) * (sumList as (fun b => sumStrictPairs cols (fun j1 j2 =>
          (M a j1 * M b j2 - M a j2 * M b j1) ^ 2)) + _)
      rw [sumList_mul_left, ihr, CommRing.left_distrib]
  rw [two_mul_two (R := R), CommRing.mul_assoc, ← hfactor, ← hrow]
  exact vilenkin_minor_fourth_moment_list rows cols M

/-- Ordered-pair Vilenkin identity over finite index sets (`4 * ∑_{i1<i2, j1<j2} det^2 = 2 * (||M||_F^4 - Tr((M^T M)^2))`). -/
theorem vilenkin_strict_minor_fourth_moment {ι : Type u} {κ : Type v} {R : Type w}
    [CommRing R] [FinIndex ι] [FinIndex κ] (M : ι → κ → R) :
    (4 : R) * sumStrictPairs (FinIndex.elems (α := ι)) (fun i1 i2 =>
      sumStrictPairs (FinIndex.elems (α := κ)) (fun j1 j2 =>
        (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2)) =
    (2 : R) * ((sumFin (fun i => sumFin (fun j => (M i j) ^ 2))) ^ 2 -
      sumFin (fun j1 => sumFin (fun j2 =>
        (sumFin (fun i => M i j1 * M i j2)) ^ 2))) :=
  vilenkin_strict_minor_fourth_moment_list (FinIndex.elems (α := ι)) (FinIndex.elems (α := κ)) M

/-- Rational strict-minor form (`exp23`):
    `∑_{i1 < i2, j1 < j2} det^2 = (1 / 2) * (||M||_F^4 - Tr((M^T M)^2))`. -/
theorem vilenkin_strict_minor_fourth_moment_rat {ι : Type u} {κ : Type v}
    [FinIndex ι] [FinIndex κ] (M : ι → κ → Rat) :
    sumStrictPairs (FinIndex.elems (α := ι)) (fun i1 i2 =>
      sumStrictPairs (FinIndex.elems (α := κ)) (fun j1 j2 =>
        (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2)) =
    (1 / 2 : Rat) * ((sumFin (fun i => sumFin (fun j => (M i j) ^ 2))) ^ 2 -
      sumFin (fun j1 => sumFin (fun j2 =>
        (sumFin (fun i => M i j1 * M i j2)) ^ 2))) := by
  have h := vilenkin_strict_minor_fourth_moment M
  rw [two_mul_two (R := Rat), Rat.mul_assoc] at h
  have hne : (2 : Rat) ≠ 0 := by decide
  have hcancel : ∀ x : Rat, (2 : Rat)⁻¹ * ((2 : Rat) * x) = x := fun x => by
    rw [← Rat.mul_assoc, Rat.inv_mul_cancel _ hne, Rat.one_mul]
  have hdiv : (2 : Rat) * sumStrictPairs (FinIndex.elems (α := ι)) (fun i1 i2 =>
      sumStrictPairs (FinIndex.elems (α := κ)) (fun j1 j2 =>
        (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2)) =
      (sumFin (fun i => sumFin (fun j => (M i j) ^ 2))) ^ 2 -
        sumFin (fun j1 => sumFin (fun j2 =>
          (sumFin (fun i => M i j1 * M i j2)) ^ 2)) := by
    have hinv := congrArg ((2 : Rat)⁻¹ * ·) h
    rwa [hcancel, hcancel] at hinv
  rw [← hdiv, Rat.div_def, Rat.one_mul, hcancel]

/-- Non-negativity corollary of the Vilenkin identity:
    `Tr((M^T M)^2) ≤ ||M||_F^4` in every linearly ordered commutative ring `R`. -/
theorem vilenkin_fourth_moment_le_frob_sq_sq {ι : Type u} {κ : Type v} {R : Type w}
    [LinearOrderedCommRing R] [FinIndex ι] [FinIndex κ] (M : ι → κ → R) :
    sumFin (fun j1 => sumFin (fun j2 => (sumFin (fun i => M i j1 * M i j2)) ^ 2)) ≤
      (sumFin (fun i => sumFin (fun j => (M i j) ^ 2))) ^ 2 := by
  let lhs : R := sumFin (fun i1 => sumFin (fun i2 =>
    sumFin (fun j1 => sumFin (fun j2 => (M i1 j1 * M i2 j2 - M i1 j2 * M i2 j1) ^ 2))))
  let x : R := (sumFin (fun i => sumFin (fun j => (M i j) ^ 2))) ^ 2 -
    sumFin (fun j1 => sumFin (fun j2 => (sumFin (fun i => M i j1 * M i j2)) ^ 2))
  have hlhs_nonneg : 0 ≤ lhs :=
    sumList_nonneg _ _ (fun _ _ => sumList_nonneg _ _ (fun _ _ =>
      sumList_nonneg _ _ (fun _ _ => sumList_nonneg _ _ (fun _ _ => sq_nonneg _))))
  have h2x_nonneg : 0 ≤ (2 : R) * x := by
    rw [← vilenkin_minor_fourth_moment M]
    exact hlhs_nonneg
  apply le_of_sub_nonneg
  change 0 ≤ x
  rcases LinearOrderedCommRing.le_total 0 x with hx | hx
  · exact hx
  · have hnx : 0 ≤ -x := neg_nonneg_of_nonpos hx
    have h2nx : 0 ≤ -((2 : R) * x) := by
      rw [← mul_neg, two_mul (-x)]
      have hsum := add_le_add hnx hnx
      rwa [CommRing.zero_add] at hsum
    have h2x_nonpos : (2 : R) * x ≤ 0 := by
      have h1 := add_le_add_right h2nx ((2 : R) * x)
      rwa [CommRing.zero_add, CommRing.add_left_neg] at h1
    have h2x_zero : (2 : R) * x = 0 := LinearOrderedCommRing.le_antisymm h2x_nonpos h2x_nonneg
    have hnx_add : (-x) + (-x) = 0 := by
      rw [← two_mul (-x), mul_neg, h2x_zero, neg_zero]
    have hnx_le0 : -x ≤ 0 := by
      have h1 := LinearOrderedCommRing.add_le_add_left hnx (-x)
      rwa [add_zero, hnx_add] at h1
    have hnx_zero : -x = 0 := LinearOrderedCommRing.le_antisymm hnx_le0 hnx
    have hx_zero : x = 0 := by rw [← neg_neg x, hnx_zero, neg_zero]
    rw [hx_zero]
    exact LinearOrderedCommRing.le_refl 0

/-! ### Section 5: Char-3 Frobenius-Cube Slot Linearization (`exp20` / `exp23` / `S144`) -/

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

/-- Theorem 5a (`exp20`/`exp23`/`S144`): Two-term Char-3 Frobenius additivity `(a + b)^3 = a^3 + b^3`. -/
theorem char3_frobenius_add {R : Type u} [CommRing R] (h3 : (3 : R) = 0) (a b : R) :
    (a + b) ^ 3 = a ^ 3 + b ^ 3 := by
  rw [cube_add_eq, h3, zero_mul, add_zero]

/-- Theorem 5b: Three-term Char-3 Frobenius additivity `(a + b + c)^3 = a^3 + b^3 + c^3`. -/
theorem char3_frobenius_add3 {R : Type u} [CommRing R] (h3 : (3 : R) = 0) (a b c : R) :
    (a + b + c) ^ 3 = a ^ 3 + b ^ 3 + c ^ 3 := by
  rw [char3_frobenius_add h3 (a + b) c, char3_frobenius_add h3 a b]

/-- Theorem 5c (`exp20`/`exp23`/`S144` Frobenius-Cube Slot Linearization):
    `(a0 + T * a1 + T^2 * a2)^3 = a0^3 + T^3 * a1^3 + T^6 * a2^3`. -/
theorem char3_frobenius_slot_linearization {R : Type u} [CommRing R] (h3 : (3 : R) = 0)
    (a0 a1 a2 T : R) :
    (a0 + T * a1 + T ^ 2 * a2) ^ 3 = a0 ^ 3 + T ^ 3 * a1 ^ 3 + T ^ 6 * a2 ^ 3 := by
  rw [char3_frobenius_add3 h3, mul_pow, mul_pow, ← pow_mul T 2 3]

/-- Char-3 negation and subtraction cube linearity (`(a - b)^3 = a^3 - b^3`). -/
theorem char3_frobenius_sub {R : Type u} [CommRing R] (h3 : (3 : R) = 0) (a b : R) :
    (a - b) ^ 3 = a ^ 3 - b ^ 3 := by
  have hneg : (-b) ^ 3 = -(b ^ (3 : Nat)) := by
    rw [pow_three (-b), pow_three b, neg_mul_neg, mul_neg]
  rw [CommRing.sub_eq_add_neg, char3_frobenius_add h3, hneg, ← CommRing.sub_eq_add_neg]

/-- Char-3 finite-sum Frobenius cube linearity: `(∑_{x ∈ xs} f x)^3 = ∑_{x ∈ xs} (f x)^3`. -/
theorem char3_frobenius_sumList {α : Type u} {R : Type v} [CommRing R] (h3 : (3 : R) = 0)
    (xs : List α) (f : α → R) :
    (sumList xs f) ^ 3 = sumList xs (fun x => (f x) ^ 3) := by
  induction xs with
  | nil =>
    change (0 : R) ^ 3 = 0
    rw [pow_three, zero_mul, zero_mul]
  | cons a as ih =>
    simp only [sumList_cons, char3_frobenius_add h3, ih]

/-- Char-3 finite-index Frobenius cube linearity over `FinIndex α`. -/
theorem char3_frobenius_sumFin {α : Type u} {R : Type v} [CommRing R] [FinIndex α]
    (h3 : (3 : R) = 0) (f : α → R) :
    (sumFin f) ^ 3 = sumFin (fun x => (f x) ^ 3) :=
  char3_frobenius_sumList h3 FinIndex.elems f

/-- Non-vacuous witness: `Fin 3` forms a `CommRing` of characteristic `3`. -/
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

theorem fin3_char_three : (3 : Fin 3) = 0 := rfl

theorem fin3_frobenius_slot_linearization (a0 a1 a2 T : Fin 3) :
    (a0 + T * a1 + T ^ 2 * a2) ^ 3 = a0 ^ 3 + T ^ 3 * a1 ^ 3 + T ^ 6 * a2 ^ 3 :=
  char3_frobenius_slot_linearization fin3_char_three a0 a1 a2 T

end OddQChar3AlgebraicBridgesCert

/-! ### Axiom Audits (`propext`, `Classical.choice`, `Quot.sound` only, zero `sorry`) -/

#print axioms OddQChar3AlgebraicBridgesCert.odd_gcd_right
#print axioms OddQChar3AlgebraicBridgesCert.neg_one_pow_odd
#print axioms OddQChar3AlgebraicBridgesCert.odd_extension_parity_invariance
#print axioms OddQChar3AlgebraicBridgesCert.odd_extension_mobius_product_sign
#print axioms OddQChar3AlgebraicBridgesCert.odd_extension_quad_char_invariance

#print axioms OddQChar3AlgebraicBridgesCert.fifty_pct_fiber_product
#print axioms OddQChar3AlgebraicBridgesCert.fifty_pct_mirror_shift
#print axioms OddQChar3AlgebraicBridgesCert.poly_even_odd_fiber_product
#print axioms OddQChar3AlgebraicBridgesCert.poly_split_fiber_product
#print axioms OddQChar3AlgebraicBridgesCert.evalPoly_composeEvenOdd_roundtrip
#print axioms OddQChar3AlgebraicBridgesCert.fiber_multiplicative_sum_bridge
#print axioms OddQChar3AlgebraicBridgesCert.fiber_multiplicative_sumFin_bridge
#print axioms OddQChar3AlgebraicBridgesCert.poly_fiber_multiplicative_sum_bridge
#print axioms OddQChar3AlgebraicBridgesCert.fiber_mirror_shift_mobius_sq_sum
#print axioms OddQChar3AlgebraicBridgesCert.exp12_even_factor_parity
#print axioms OddQChar3AlgebraicBridgesCert.exp12_finite_fiber_mobius_sum
#print axioms OddQChar3AlgebraicBridgesCert.exp12_finite_fiber_mobius_sumFin

#print axioms OddQChar3AlgebraicBridgesCert.cauchy_schwarz_gap_eq
#print axioms OddQChar3AlgebraicBridgesCert.cauchy_schwarz_sumList_one
#print axioms OddQChar3AlgebraicBridgesCert.k1_cauchy_schwarz_trace_bound_list
#print axioms OddQChar3AlgebraicBridgesCert.k1_cauchy_schwarz_trace_bound
#print axioms OddQChar3AlgebraicBridgesCert.k1_cauchy_schwarz_trace_bound_int
#print axioms OddQChar3AlgebraicBridgesCert.k1_cauchy_schwarz_trace_bound_rat
#print axioms OddQChar3AlgebraicBridgesCert.k1_cauchy_schwarz_trace_bound_fin
#print axioms OddQChar3AlgebraicBridgesCert.k1_sigma2_le_frob_bound

#print axioms OddQChar3AlgebraicBridgesCert.vilenkin_minor_fourth_moment_list
#print axioms OddQChar3AlgebraicBridgesCert.vilenkin_minor_fourth_moment
#print axioms OddQChar3AlgebraicBridgesCert.vilenkin_strict_minor_fourth_moment_list
#print axioms OddQChar3AlgebraicBridgesCert.vilenkin_strict_minor_fourth_moment
#print axioms OddQChar3AlgebraicBridgesCert.vilenkin_strict_minor_fourth_moment_rat
#print axioms OddQChar3AlgebraicBridgesCert.vilenkin_fourth_moment_le_frob_sq_sq

#print axioms OddQChar3AlgebraicBridgesCert.cube_add_eq
#print axioms OddQChar3AlgebraicBridgesCert.char3_frobenius_add
#print axioms OddQChar3AlgebraicBridgesCert.char3_frobenius_add3
#print axioms OddQChar3AlgebraicBridgesCert.char3_frobenius_slot_linearization
#print axioms OddQChar3AlgebraicBridgesCert.char3_frobenius_sub
#print axioms OddQChar3AlgebraicBridgesCert.char3_frobenius_sumList
#print axioms OddQChar3AlgebraicBridgesCert.char3_frobenius_sumFin
#print axioms OddQChar3AlgebraicBridgesCert.fin3_frobenius_slot_linearization
