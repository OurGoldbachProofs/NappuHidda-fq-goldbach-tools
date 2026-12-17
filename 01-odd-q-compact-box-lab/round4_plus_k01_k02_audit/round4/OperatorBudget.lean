import Init

/-!
Integer exponent budgets only. This file does not assert any bound on a
Fourier coefficient, operator, or exceptional set. All differences of
exponents are computed in Int; the explicit positive parts are intentional.
-/
namespace OperatorBudget
set_option exponentiation.threshold 320

def Box (k d b : Int) : Prop :=
  0 < k ∧ 128*k ≤ d ∧ 128*k ≤ b ∧ d+b ≤ 296*k

def m (k d b : Int) : Int := 400*k-d-b

def pos (x : Int) : Int := max x 0

def regular (k d b e c : Int) : Int :=
  400*k + m k d b - 2*e - pos (c-d) - pos (c-b)

def exceptionalMain (k b c : Int) : Int :=
  400*k-b-c-pos (c-b)

def exceptionalError (k d b e c : Int) : Int :=
  400*k + m k d b + 2*d - 2*e - c - pos (c-b)

theorem box_bounds {k d b : Int} (h : Box k d b) :
    104*k ≤ m k d b ∧ d ≤ 168*k ∧ b ≤ 168*k ∧
    128*k ≤ min d b ∧ min d b ≤ 148*k := by
  unfold Box at h
  unfold m
  omega

theorem regular_max (k d b e c : Int) :
    regular k d b e c = 800*k - 2*e - max d c - max b c := by
  unfold regular m pos
  omega

theorem regular_budget {k d b e c : Int} (h : Box k d b)
    (he : e ≤ c) (hs : e+c ≤ 382*k) :
    36*k ≤ regular k d b e c := by
  rw [regular_max]
  unfold Box at h
  omega

theorem frobenius_budget {k d b e c : Int} (h : Box k d b)
    (he : e ≤ 154*k) (hc : c ≤ 154*k) :
    36*k ≤ regular k d b e c - min (min d b) c := by
  rw [regular_max]
  unfold Box at h
  omega

/-- In the j = 0, e = c specialization, e does not appear separately.
    Both row and column orientations are covered. -/
theorem exceptional_main_budget {k d b c : Int} (h : Box k d b) (hc : c ≤ 182*k) :
    36*k ≤ exceptionalMain k b c ∧ 36*k ≤ exceptionalMain k d c := by
  unfold Box at h
  unfold exceptionalMain pos
  omega

theorem exceptional_error_max (k d b e c : Int) :
    exceptionalError k d b e c = 800*k + d - 2*e - c - max b c := by
  unfold exceptionalError m pos
  omega

/-- In fact the two error budgets save at least d and b respectively. -/
theorem exceptional_error_strong {k d b e c : Int} (h : Box k d b)
    (he : e ≤ c) (hc : c ≤ 200*k) :
    d ≤ exceptionalError k d b e c ∧ b ≤ exceptionalError k b d e c := by
  rw [exceptional_error_max, exceptional_error_max]
  unfold Box at h
  omega

theorem exceptional_error_budget {k d b e c : Int} (h : Box k d b)
    (he : e ≤ c) (hc : c ≤ 200*k) :
    36*k ≤ exceptionalError k d b e c ∧ 36*k ≤ exceptionalError k b d e c := by
  obtain ⟨hd, hb⟩ := exceptional_error_strong h he hc
  unfold Box at h
  omega

/-- The coefficient 36 cannot be increased uniformly in these three
    displayed budgets. Each witness uses the balanced d = b = 148k. -/
theorem corners (k : Int) (hk : 0 < k) :
    Box k (148*k) (148*k) ∧
    regular k (148*k) (148*k) (191*k) (191*k) = 36*k ∧
    regular k (148*k) (148*k) (154*k) (154*k) -
      min (min (148*k) (148*k)) (154*k) = 36*k ∧
    exceptionalMain k (148*k) (182*k) = 36*k := by
  unfold Box regular m exceptionalMain pos
  omega


/-- 299 is the least integer base clearing this power test at the
    balanced corner. This is an arithmetic fact, not a field-size theorem. -/
theorem threshold : (298 : Nat)^36 < 2^296 ∧ (2 : Nat)^296 < 299^36 := by decide

/-- Convert to natural exponents only after using the signed box bounds. -/
theorem power_budget {k d b : Int} (h : Box k d b) {q : Nat} (hq : 299 ≤ q) :
    (2 : Nat)^((2 * min d b).toNat) < q^((36*k).toNat) := by
  obtain ⟨_, _, _, hl, hu⟩ := box_bounds h
  have hk := h.1
  have ht : k.toNat ≠ 0 := by omega
  have he : (2 * min d b).toNat ≤ 296 * k.toNat := by omega
  have hf : (36*k).toNat = 36 * k.toNat := by omega
  rw [hf]
  calc
    _ ≤ (2 : Nat) ^ (296 * k.toNat) := Nat.pow_le_pow_right (by decide) he
    _ = ((2 : Nat)^296) ^ k.toNat := Nat.pow_mul _ _ _
    _ < ((299 : Nat)^36) ^ k.toNat := Nat.pow_lt_pow_left threshold.2 ht
    _ = (299 : Nat) ^ (36 * k.toNat) := (Nat.pow_mul _ _ _).symm
    _ ≤ _ := Nat.pow_le_pow_left hq _

theorem power_300 {k d b : Int} (h : Box k d b) :
    (2 : Nat)^((2 * min d b).toNat) < 300^((36*k).toNat) :=
  power_budget h (q := 300) (by decide)

/-- Any signed budget clearing 36k admits the same strict comparison. -/
theorem absorb {k d b r : Int} (h : Box k d b) (hr : 36*k ≤ r)
    {q : Nat} (hq : 299 ≤ q) :
    (2 : Nat)^((2 * min d b).toNat) < q^r.toNat := by
  apply Nat.lt_of_lt_of_le (power_budget h hq)
  exact Nat.pow_le_pow_right (by omega) (by omega)

end OperatorBudget

