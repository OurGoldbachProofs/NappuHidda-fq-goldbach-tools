/-
  OddQSylvesterCert.lean — Zero-Mathlib Lean 4.36.0 Certificate
  Author: nap

  Standalone pure-Lean formalization for the odd-characteristic compact-box push:
    1. Upper-triangular Sylvester elimination codimension drop:
       eliminating the top `(n - L' - c0 + 1)` w-independent rows from the `(2n - 2)`
       Sylvester system leaves `n + L' + c0 - 3` remaining equations.
    2. Candidate 2A exact cleared-denominator integer bounds for
       Lambda(rho) = (4*rho - 2) * (2*rho / (2*rho - 1))^{2*rho}:
       - Short-Interval 1-point Chowla (eta = 1/2, rho_eff = 3): Lambda(3)^4 < 794,969
       - Short-Interval 2-point Chowla (eta = 1/2, rho_eff = 6): Lambda(6)^4 < 15,259,548
       - Short-Interval 1-point Chowla (eta = 1/4, rho_eff = 5): Lambda(5)^4 < 7,102,147
    3. Candidate 1a/1b exact cleared-denominator certificates for
       Short-Interval 1-point Chowla (s = 1, eta = 1/2, rho = 4):
       - Candidate 1a (kappa ~ (2/3)*L, exponent 3): Lambda(4)^3 < 67,639
       - Candidate 1b (kappa = L, exponent 2): Lambda(4)^2 < 1,661

  Zero Mathlib imports, pure kernel terms and `decide` only, empty axiom list `[]`
  across all `#print axioms` checks.
-/

namespace OddQSylvesterCert

/-! ### Section 1: Pure Zero-Axiom Nat Helpers & Upper-Triangular Sylvester Elimination -/

private theorem add_mul_ax0 (a b c : Nat) : (a + b) * c = a * c + b * c :=
  Eq.trans (Nat.mul_comm (a + b) c)
    (Eq.trans (Nat.mul_add c a b)
      (Eq.trans (congrArg (· + c * b) (Nat.mul_comm c a))
        (congrArg (a * c + ·) (Nat.mul_comm c b))))

private theorem succ_sub_succ_ax0 (a : Nat) : ∀ b : Nat, (a + 1) - (b + 1) = a - b
  | 0 => rfl
  | b + 1 => congrArg Nat.pred (succ_sub_succ_ax0 a b)

private theorem add_sub_cancel_ax0 (n : Nat) : ∀ m : Nat, (n + m) - m = n
  | 0 => rfl
  | m + 1 => Eq.trans (succ_sub_succ_ax0 (n + m) m) (add_sub_cancel_ax0 n m)

private theorem add_sub_add_right_ax0 (a b : Nat) : ∀ c : Nat, (a + c) - (b + c) = a - b
  | 0 => rfl
  | c + 1 => Eq.trans (succ_sub_succ_ax0 (a + c) (b + c)) (add_sub_add_right_ax0 a b c)

private theorem sub_add_cancel_ax0 : ∀ {n m : Nat}, m ≤ n → (n - m) + m = n
  | _, 0, _ => rfl
  | 0, _ + 1, h => nomatch h
  | n + 1, m + 1, h =>
    Eq.trans
      (congrArg (· + (m + 1)) (succ_sub_succ_ax0 n m))
      (congrArg Nat.succ (sub_add_cancel_ax0 (Nat.le_of_succ_le_succ h)))

/-- Upper-triangular Sylvester elimination codimension drop:
    starting from `2 * n - 2` Sylvester rows and eliminating the top `n - L' - c0 + 1`
    w-independent rows leaves `n + L' + c0 - 3` active equations. -/
theorem sylvester_elim_codim_drop (n L' c0 : Nat)
    (h1 : c0 + L' + 1 ≤ n) (h2 : 3 ≤ n + L' + c0) :
    (2 * n - 2) - (n - L' - c0 + 1) = n + L' + c0 - 3 := by
  let _ := h2
  let k := n - (c0 + L' + 1)
  let m := L' + c0
  have hn_raw : k + (c0 + L' + 1) = n := sub_add_cancel_ax0 h1
  have hm_comm : c0 + L' = m := Nat.add_comm c0 L'
  have hn_km1 : (k + m) + 1 = n :=
    have e1 : (k + m) + 1 = k + (m + 1) := Nat.add_assoc k m 1
    have e2 : k + (m + 1) = k + (c0 + L' + 1) :=
      congrArg (fun x => k + (x + 1)) hm_comm.symm
    Eq.trans e1 (Eq.trans e2 hn_raw)
  have hn_split : ((k + 1) + c0) + L' = n :=
    have e1 : ((k + 1) + c0) + L' = (k + 1) + (c0 + L') := Nat.add_assoc (k + 1) c0 L'
    have e2 : (k + 1) + (c0 + L') = (k + 1) + m := congrArg ((k + 1) + ·) hm_comm
    have e3 : (k + 1) + m = k + (1 + m) := Nat.add_assoc k 1 m
    have e4 : k + (1 + m) = k + (m + 1) := congrArg (k + ·) (Nat.add_comm 1 m)
    have e5 : k + (m + 1) = (k + m) + 1 := (Nat.add_assoc k m 1).symm
    Eq.trans e1 (Eq.trans e2 (Eq.trans e3 (Eq.trans e4 (Eq.trans e5 hn_km1))))
  have hsub_L' : n - L' = (k + 1) + c0 :=
    Eq.trans (congrArg (· - L') hn_split.symm) (add_sub_cancel_ax0 ((k + 1) + c0) L')
  have hsub_c0 : n - L' - c0 = k + 1 :=
    Eq.trans (congrArg (· - c0) hsub_L') (add_sub_cancel_ax0 (k + 1) c0)
  have h_elim_eq : n - L' - c0 + 1 = 2 + k :=
    have e1 : n - L' - c0 + 1 = (k + 1) + 1 := congrArg (· + 1) hsub_c0
    have e2 : (k + 1) + 1 = k + 2 := rfl
    Eq.trans e1 (Eq.trans e2 (Nat.add_comm k 2))
  have h2n_eq : 2 * n = ((k + m) + (k + m)) + 2 :=
    have e1 : 2 * n = 2 * ((k + m) + 1) := congrArg (2 * ·) hn_km1.symm
    have e2 : 2 * ((k + m) + 1) = 2 * (k + m) + 2 * 1 := Nat.mul_add 2 (k + m) 1
    have e3 : 2 * (k + m) = (1 + 1) * (k + m) := rfl
    have e4 : (1 + 1) * (k + m) = 1 * (k + m) + 1 * (k + m) := add_mul_ax0 1 1 (k + m)
    have e5 : 1 * (k + m) + 1 * (k + m) = (k + m) + (k + m) :=
      Eq.trans (congrArg (· + 1 * (k + m)) (Nat.one_mul (k + m)))
        (congrArg ((k + m) + ·) (Nat.one_mul (k + m)))
    have e6 : 2 * 1 = 2 := rfl
    Eq.trans e1 (Eq.trans e2
      (Eq.trans (congrArg (· + 2 * 1) (Eq.trans e3 (Eq.trans e4 e5)))
        (congrArg (((k + m) + (k + m)) + ·) e6)))
  have h2n_sub2 : 2 * n - 2 = (k + (m + m)) + k :=
    have e1 : 2 * n - 2 = (((k + m) + (k + m)) + 2) - 2 := congrArg (· - 2) h2n_eq
    have e2 : (((k + m) + (k + m)) + 2) - 2 = (k + m) + (k + m) :=
      add_sub_cancel_ax0 ((k + m) + (k + m)) 2
    have e3 : (k + m) + (k + m) = (k + m) + (m + k) :=
      congrArg ((k + m) + ·) (Nat.add_comm k m)
    have e4 : (k + m) + (m + k) = ((k + m) + m) + k :=
      (Nat.add_assoc (k + m) m k).symm
    have e5 : ((k + m) + m) + k = (k + (m + m)) + k :=
      congrArg (· + k) (Nat.add_assoc k m m)
    Eq.trans e1 (Eq.trans e2 (Eq.trans e3 (Eq.trans e4 e5)))
  have h_lhs : (2 * n - 2) - (n - L' - c0 + 1) = (k + (m + m)) - 2 :=
    have e1 : (2 * n - 2) - (n - L' - c0 + 1) = ((k + (m + m)) + k) - (2 + k) :=
      Eq.trans (congrArg (· - (n - L' - c0 + 1)) h2n_sub2)
        (congrArg (((k + (m + m)) + k) - ·) h_elim_eq)
    Eq.trans e1 (add_sub_add_right_ax0 (k + (m + m)) 2 k)
  have h_rhs : n + L' + c0 - 3 = (k + (m + m)) - 2 :=
    have e1 : n + L' + c0 = n + m := Nat.add_assoc n L' c0
    have e2 : n + m = ((k + m) + 1) + m := congrArg (· + m) hn_km1.symm
    have e3 : ((k + m) + 1) + m = (k + m) + (1 + m) := Nat.add_assoc (k + m) 1 m
    have e4 : (k + m) + (1 + m) = (k + m) + (m + 1) :=
      congrArg ((k + m) + ·) (Nat.add_comm 1 m)
    have e5 : (k + m) + (m + 1) = ((k + m) + m) + 1 := (Nat.add_assoc (k + m) m 1).symm
    have e6 : ((k + m) + m) + 1 = (k + (m + m)) + 1 :=
      congrArg (· + 1) (Nat.add_assoc k m m)
    have hsum : n + L' + c0 = (k + (m + m)) + 1 :=
      Eq.trans e1 (Eq.trans e2 (Eq.trans e3 (Eq.trans e4 (Eq.trans e5 e6))))
    have e7 : n + L' + c0 - 3 = ((k + (m + m)) + 1) - (2 + 1) :=
      congrArg (· - 3) hsum
    Eq.trans e7 (succ_sub_succ_ax0 (k + (m + m)) 2)
  exact Eq.trans h_lhs h_rhs.symm

/-! ### Section 2: Candidate 2A — Cleared-Denominator Short-Interval Chowla Bounds -/

/-- Candidate 2A (`s = 1`, `eta = 1/2`, `rho_eff = 3`): `Lambda(3)^4 < 794,969`. -/
theorem short_chowla_s1_eta_half_improved :
    (10 ^ 4 : Nat) * 6 ^ 24 < 794969 * 5 ^ 24 := by
  decide

/-- Candidate 2A (`s = 2`, `eta = 1/2`, `rho_eff = 6`): `Lambda(6)^4 < 15,259,548`. -/
theorem short_chowla_s2_eta_half_improved :
    (22 ^ 4 : Nat) * 12 ^ 48 < 15259548 * 11 ^ 48 := by
  decide

/-- Candidate 2A (`s = 1`, `eta = 1/4`, `rho_eff = 5`): `Lambda(5)^4 < 7,102,147`. -/
theorem short_chowla_s1_eta_quarter_improved :
    (18 ^ 4 : Nat) * 10 ^ 40 < 7102147 * 9 ^ 40 := by
  decide

/-! ### Section 3: Candidate 1a/1b — Short-Interval Chowla (`s = 1`, `eta = 1/2`, `rho = 4`) -/

/-- Candidate 1a (`kappa ~ (2/3) * L`, exponent `3`, `rho = 4`): `Lambda(4)^3 < 67,639`. -/
theorem short_chowla_cand1a_kappa_2_3 :
    (14 ^ 3 : Nat) * 8 ^ 24 < 67639 * 7 ^ 24 := by
  decide

/-- Candidate 1b (`kappa = L`, exponent `2`, `rho = 4`): `Lambda(4)^2 < 1,661`. -/
theorem short_chowla_cand1b_kappa_full :
    (14 ^ 2 : Nat) * 8 ^ 16 < 1661 * 7 ^ 16 := by
  decide

end OddQSylvesterCert

#print axioms OddQSylvesterCert.sylvester_elim_codim_drop
#print axioms OddQSylvesterCert.short_chowla_s1_eta_half_improved
#print axioms OddQSylvesterCert.short_chowla_s2_eta_half_improved
#print axioms OddQSylvesterCert.short_chowla_s1_eta_quarter_improved
#print axioms OddQSylvesterCert.short_chowla_cand1a_kappa_2_3
#print axioms OddQSylvesterCert.short_chowla_cand1b_kappa_full
