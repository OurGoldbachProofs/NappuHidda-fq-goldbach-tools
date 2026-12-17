import Init

/-!
Finite Schur inequalities.  Matrix and vector entries in the main lemmas
are nonnegative magnitudes.  The signed specialization uses Int.natAbs.
The separate exponent comparisons are over Int, with no rounded halves.
This file does not assert the sparsity or unitarity of any analytic kernel.
-/
namespace SparseUnitary

variable {I J : Type}

def sigma : List I → (I → Nat) → Nat
  | [], _ => 0
  | i :: is, f => f i + sigma is f

theorem mono (xs : List I) (f g : I → Nat)
    (h : ∀ x ∈ xs, f x ≤ g x) : sigma xs f ≤ sigma xs g := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    exact Nat.add_le_add (h x (.head xs)) (ih (fun y hy => h y (.tail x hy)))

theorem add_sum (xs : List I) (f g : I → Nat) :
    sigma xs (fun x => f x + g x) = sigma xs f + sigma xs g := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp only [sigma, ih]; omega

theorem mul_sum (xs : List I) (a : Nat) (f : I → Nat) :
    sigma xs (fun x => a * f x) = a * sigma xs f := by
  induction xs with
  | nil => simp [sigma]
  | cons x xs ih => simp only [sigma, ih, Nat.mul_add]

theorem sum_mul (xs : List I) (f : I → Nat) (a : Nat) :
    sigma xs (fun x => f x * a) = sigma xs f * a := by
  induction xs with
  | nil => simp [sigma]
  | cons x xs ih => simp only [sigma, ih, Nat.add_mul]

theorem swap (xs : List I) (ys : List J) (f : I → J → Nat) :
    sigma xs (fun i => sigma ys (f i)) =
    sigma ys (fun j => sigma xs (fun i => f i j)) := by
  induction xs with
  | nil =>
    simp only [sigma]
    induction ys with
    | nil => rfl
    | cons j ys ih => simp only [sigma, ← ih, Nat.zero_add]
  | cons i xs ih => simp only [sigma, add_sum, ih]

theorem cross (x y : Nat) : 2*x*y ≤ x^2 + y^2 := by
  rcases Nat.le_total x y with h | h
  · obtain ⟨t,rfl⟩ := Nat.exists_eq_add_of_le h
    have e : x^2 + (x+t)^2 = 2*x*(x+t) + t^2 := by grind
    omega
  · obtain ⟨t,rfl⟩ := Nat.exists_eq_add_of_le h
    have e : (y+t)^2 + y^2 = 2*(y+t)*y + t^2 := by grind
    omega

def bil (is : List I) (js : List J) (A : I → J → Nat) (x : I → Nat) (y : J → Nat) :=
  sigma is (fun i => sigma js (fun j => A i j * x i * y j))

def sqSum (is : List I) (x : I → Nat) := sigma is (fun i => x i ^ 2)

theorem entry_bound (w x y : Nat) :
    2 * (w*x*y) ≤ w*x^2 + w*y^2 := by
  have h := Nat.mul_le_mul_left w (cross x y)
  rw [Nat.mul_add] at h
  exact Nat.le_trans (Nat.le_of_eq (by grind)) h

/-- Unequal row and column caps are allowed. -/
theorem schur_add (is : List I) (js : List J) (A : I → J → Nat)
    (x : I → Nat) (y : J → Nat) (M N : Nat)
    (hr : ∀ i ∈ is, sigma js (A i) ≤ M)
    (hc : ∀ j ∈ js, sigma is (fun i => A i j) ≤ N) :
    2 * bil is js A x y ≤ M * sqSum is x + N * sqSum js y := by
  have h := mono is _ _ (fun i _ => mono js _ _ (fun j _ =>
    entry_bound (A i j) (x i) (y j)))
  simp only [mul_sum, add_sum] at h
  apply Nat.le_trans h
  rw [swap is js (fun i j => A i j * y j ^ 2)]
  apply Nat.add_le_add
  · unfold sqSum
    rw [← mul_sum]
    apply mono
    intro i hi
    rw [sum_mul]
    exact Nat.mul_le_mul_right _ (hr i hi)
  · unfold sqSum
    rw [← mul_sum]
    apply mono
    intro j hj
    rw [sum_mul]
    exact Nat.mul_le_mul_right _ (hc j hj)

/-- Integer absolute values give nonnegative integer magnitudes. -/
theorem signed_schur (is : List I) (js : List J) (A : I → J → Int)
    (x : I → Int) (y : J → Int) (M : Nat)
    (hr : ∀ i ∈ is, sigma js (fun j => (A i j).natAbs) ≤ M)
    (hc : ∀ j ∈ js, sigma is (fun i => (A i j).natAbs) ≤ M) :
    2 * sigma is (fun i => sigma js (fun j =>
      (A i j).natAbs * (x i).natAbs * (y j).natAbs)) ≤
    M * (sigma is (fun i => (x i).natAbs ^ 2) +
         sigma js (fun j => (y j).natAbs ^ 2)) := by
  rw [Nat.mul_add]
  exact schur_add is js (fun i j => (A i j).natAbs)
    (fun i => (x i).natAbs) (fun j => (y j).natAbs) M M hr hc


/-- Optimize the two integer test scales without extracting square roots. -/
theorem optimize (T U V : Nat)
    (h : ∀ r s : Nat, 2*(r*s*T) ≤ r^2*U + s^2*V) : T^2 ≤ U*V := by
  by_cases hu : U = 0
  · subst U
    have h0 := h (V+1) 1
    simp only [Nat.mul_one, Nat.mul_zero, Nat.zero_add, Nat.one_pow, Nat.one_mul] at h0
    have ht : T = 0 := by
      by_cases hn : T = 0
      · exact hn
      have hlo := Nat.mul_le_mul_left (V+1) (show 1 ≤ T by omega)
      rw [Nat.mul_one] at hlo
      omega
    simp [ht]
  · have hp := h T U
    have e : 2*(T*U*T) = T^2*U + T^2*U := by grind
    rw [e] at hp
    have hq : U*T^2 ≤ U*(U*V) := by
      rw [Nat.mul_comm U (T^2), ← Nat.mul_assoc, ← Nat.pow_two]
      omega
    exact Nat.le_of_mul_le_mul_left hq (by omega)

/-- Stronger multiplicative Schur test; no equal-norm restriction. -/
theorem schur_product (is : List I) (js : List J) (A : I → J → Nat)
    (x : I → Nat) (y : J → Nat) (M N : Nat)
    (hr : ∀ i ∈ is, sigma js (A i) ≤ M)
    (hc : ∀ j ∈ js, sigma is (fun i => A i j) ≤ N) :
    (bil is js A x y)^2 ≤ M * N * sqSum is x * sqSum js y := by
  have he : M*N*sqSum is x*sqSum js y = (M*sqSum is x)*(N*sqSum js y) := by grind
  rw [he]
  apply optimize
  intro r s
  have hh := schur_add is js A (fun i => r*x i) (fun j => s*y j) M N hr hc
  have ep (i : I) (j : J) :
      A i j * (r*x i) * (s*y j) = (r*s)*(A i j * x i * y j) := by grind
  have ex (i : I) : (r*x i)^2 = r^2*x i^2 := by grind
  have ey (j : J) : (s*y j)^2 = s^2*y j^2 := by grind
  unfold bil sqSum at hh ⊢
  simp only [ep, ex, ey, mul_sum] at hh
  rw [Nat.mul_left_comm (r^2) M, Nat.mul_left_comm (s^2) N]
  exact hh

/-- Sparsity is counted with multiplicity. -/
def support (xs : List I) (f : I → Nat) := xs.filter (fun i => !decide (f i = 0))

theorem sparse_cap (xs : List I) (f : I → Nat) (W : Nat)
    (h : ∀ i ∈ xs, f i ≤ W) :
    sigma xs f ≤ (support xs f).length * W := by
  induction xs with
  | nil => simp [sigma]
  | cons i xs ih =>
    have ht := ih (fun j hj => h j (.tail i hj))
    have hi := h i (.head xs)
    unfold support at ht ⊢
    by_cases hz : f i = 0
    · simp [sigma, hz, ht]
    · simp [sigma, hz, Nat.add_mul]
      omega

theorem sparse_schur (is : List I) (js : List J) (A : I → J → Nat)
    (x : I → Nat) (y : J → Nat) (W R C : Nat)
    (hw : ∀ i ∈ is, ∀ j ∈ js, A i j ≤ W)
    (hr : ∀ i ∈ is, (support js (A i)).length ≤ R)
    (hc : ∀ j ∈ js, (support is (fun i => A i j)).length ≤ C) :
    (bil is js A x y)^2 ≤ (R*W)*(C*W)*sqSum is x*sqSum js y := by
  apply schur_product
  · intro i hi
    exact Nat.le_trans (sparse_cap js (A i) W (hw i hi))
      (Nat.mul_le_mul_right W (hr i hi))
  · intro j hj
    exact Nat.le_trans (sparse_cap is (fun i => A i j) W (fun i hi => hw i hi j hj))
      (Nat.mul_le_mul_right W (hc j hj))

/-- 2*(t-j)+(j-1)-2*(82k) = 2*(18k)-1+(200k-j), for t = 200k.
    This retains the half-unit loss exactly, without integer division. -/
theorem mixed_half (k t j : Int) (ht : t = 200*k) (hj : j ≤ t) :
    2*(18*k)-1 ≤ 2*(t-j) + (j-1) - 2*(82*k) := by omega

theorem mixed_direct (k t j : Int) (ht : t = 200*k) (hj : j ≤ 182*k) :
    18*k ≤ t-j := by omega

theorem mixed_endpoint (k : Int) :
    2*(200*k-200*k) + (200*k-1) - 2*(82*k) = 2*(18*k)-1 ∧
    200*k-182*k = 18*k := by omega

end SparseUnitary

