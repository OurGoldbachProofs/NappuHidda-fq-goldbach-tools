import Mathlib.Algebra.Polynomial.FieldDivision
import Mathlib.Algebra.Polynomial.BigOperators
import Mathlib.Data.Fintype.Pigeonhole
import Mathlib.Data.Fintype.Pi
import Mathlib.LinearAlgebra.Pi

open Polynomial
open scoped BigOperators


namespace HalfConductor
variable {K : Type} [Field K]
noncomputable section

def build {r : ℕ} (v : Fin (r+1) → K) : K[X] :=
  ∑ i, C (v i) * X ^ (i.val)

theorem read_back {r : ℕ} (v : Fin (r+1) → K) (i : Fin (r+1)) :
    (build v).coeff i.val = v i := by
  unfold build
  rw [finsetSum_coeff, Finset.sum_eq_single_of_mem i (Finset.mem_univ _)]
  · simp
  · intro j _ h
    exact (coeff_C_mul_X_pow _ _ _).trans (ite_eq_right (fun he => h (Fin.ext he.symm)))

theorem deg_build {r : ℕ} (v : Fin (r+1) → K) :
    (build v).natDegree ≤ r := by
  apply natDegree_sum_le_of_forall_le
  intro i _
  exact (natDegree_C_mul_le _ _).trans ((natDegree_X_pow _).le.trans (Nat.le_of_lt_succ i.isLt))

theorem vanish_from_monomials (θ : K[X] →ₗ[K] K) (D : K[X]) (r : ℕ)
    (h : ∀ i < r, θ (D * X^i) = 0) (Z : K[X]) (hz : Z.natDegree < r) :
    θ (D * Z) = 0 := by
  rw [Z.as_sum_range_C_mul_X_pow' hz, Finset.mul_sum, map_sum]
  apply Finset.sum_eq_zero
  intro i hi
  rw [← mul_assoc, mul_comm D, mul_assoc, ← smul_eq_C_mul, map_smul,
    h i (Finset.mem_range.mp hi), smul_zero]

/-- Every additive frequency from a linear functional on polynomial
coefficients has a monic annihilator of degree at most r, on V_r.
No rank restriction or asymptotic hypothesis. -/
theorem monic_annihilator [Fintype K] (r : ℕ) (θ : K[X] →ₗ[K] K) :
    ∃ E : K[X], E.Monic ∧ E.natDegree ≤ r ∧
      ∀ Z : K[X], Z.natDegree < r → θ (E*Z) = 0 := by
  classical
  let hmap : (Fin (r+1) → K) → (Fin r → K) :=
    fun v j => θ (build v * X ^ j.val)
  have hlt : Fintype.card (Fin r → K) < Fintype.card (Fin (r+1) → K) := by
    simp only [Fintype.card_fun, Fintype.card_fin]
    exact Nat.pow_lt_pow_right Fintype.one_lt_card (Nat.lt_succ_self r)
  obtain ⟨v, w, hne, hsame⟩ := Fintype.exists_ne_map_eq_of_card_lt hmap hlt
  let D := build v - build w
  have hd : D ≠ 0 := by
    intro e
    have he : build v = build w := sub_eq_zero.mp e
    apply hne
    funext i
    rw [← read_back v i, ← read_back w i, he]
  have hD : D.natDegree ≤ r :=
    (natDegree_sub_le _ _).trans (max_le (deg_build v) (deg_build w))
  have hv : ∀ i < r, θ (D * X ^ i) = 0 := by
    intro i hi
    dsimp only [D]
    rw [sub_mul, map_sub]
    exact sub_eq_zero.mpr (congrFun hsame ⟨i,hi⟩)
  refine ⟨D * C D.leadingCoeff⁻¹, monic_mul_leadingCoeff_inv hd,
    (natDegree_mul_C_le _ _).trans hD, ?_⟩
  intro Z hz
  rw [mul_comm D, mul_assoc, ← smul_eq_C_mul, map_smul,
    vanish_from_monomials θ D r hv Z hz, smul_zero]

/-- Once the common difference is in E V_r, the two values agree. -/
theorem same_fiber [Fintype K] (r : ℕ) (θ : K[X] →ₗ[K] K) :
    ∃ E : K[X], E.Monic ∧ E.natDegree ≤ r ∧
      ∀ A B Z : K[X], Z.natDegree < r → A - B = E*Z → θ A = θ B := by
  obtain ⟨E, hm, hd, h⟩ := monic_annihilator r θ
  refine ⟨E, hm, hd, ?_⟩
  intro A B Z hz he
  have hk := h Z hz
  rw [← he, map_sub] at hk
  exact sub_eq_zero.mp hk

/-- On the 2r free coefficients, theta factors through residue modulo E
and the top r - natDegree E places. Equality of coefficients beyond the
2r free places is automatic for input polynomials with the same leading term. -/
theorem half_depth [Fintype K] (r : ℕ) (θ : K[X] →ₗ[K] K) :
    ∃ E : K[X], E.Monic ∧ E.natDegree ≤ r ∧
      ∀ A B : K[X], E ∣ A - B →
        (∀ i, r + E.natDegree ≤ i → A.coeff i = B.coeff i) → θ A = θ B := by
  obtain ⟨E, hm, hd, h⟩ := same_fiber r θ
  refine ⟨E, hm, hd, ?_⟩
  intro A B hab hi
  obtain ⟨Z, hz⟩ := hab
  by_cases hn : Z = 0
  · rw [hn, mul_zero] at hz
    rw [sub_eq_zero.mp hz]
  · apply h A B Z _ hz
    by_contra hbad
    have hl : r + E.natDegree ≤ (A - B).natDegree := by
      rw [hz, natDegree_mul hm.ne_zero hn, Nat.add_comm]
      exact Nat.add_le_add (Nat.le_refl _) (Nat.le_of_not_lt hbad)
    have ha := hi _ hl
    have hk : (A-B).leadingCoeff = 0 := by
      rw [← coeff_natDegree, coeff_sub, ha, sub_self]
    have hnz : A-B ≠ 0 := hz.symm ▸ mul_ne_zero hm.ne_zero hn
    exact (leadingCoeff_ne_zero.mpr hnz) hk

/-- A linear functional known modulo a polynomial. -/
def Through (E : K[X]) (f : K[X] →ₗ[K] K) : Prop :=
  ∀ A B : K[X], E ∣ A - B → f A = f B

def Primitive (E : K[X]) (f : K[X] →ₗ[K] K) : Prop :=
  E.Monic ∧ Through E f ∧ ∀ D : K[X], Through D f → E ∣ D

/-- A residue representative is either zero or of strictly lower degree. -/
theorem rem_small (A : K[X]) {E : K[X]} (hm : E.Monic) :
    A %ₘ E = 0 ∨ (A %ₘ E).natDegree < E.natDegree := by
  by_cases h : E = 1
  · exact Or.inl (h.symm ▸ modByMonic_one A)
  · exact Or.inr (natDegree_modByMonic_lt A hm h)

/-- Actual linear splitting. The upper component vanishes on V_(r+deg E).
    For n ≥ 2r this leaves at most n-r-deg E digits on V_n. -/
theorem rectangular_split [Fintype K] (r : ℕ) (θ : K[X] →ₗ[K] K) :
    ∃ (E : K[X]) (f u : K[X] →ₗ[K] K), E.Monic ∧ E.natDegree ≤ r ∧
      Through E f ∧ (∀ A : K[X], A.natDegree < r + E.natDegree → u A = 0) ∧
      θ = f + u := by
  obtain ⟨E, hm, hd, h⟩ := half_depth r θ
  let f := θ.comp (modByMonicHom E)
  refine ⟨E, f, θ - f, hm, hd, ?_, ?_, by simp⟩
  · intro A B hab
    have hz : f (A-B) = 0 := by
      change θ ((A-B) %ₘ E) = 0
      rw [(modByMonic_eq_zero_iff_dvd hm).mpr hab, map_zero]
    rwa [map_sub, sub_eq_zero] at hz
  · intro A ha
    change θ A - θ (A %ₘ E) = 0
    apply sub_eq_zero.mpr
    apply Eq.symm
    apply h _ _ (dvd_modByMonic_sub A E)
    intro i hi
    rw [coeff_eq_zero_of_natDegree_lt (show A.natDegree < i by omega)]
    rcases rem_small A hm with hz | ht
    · rw [hz, coeff_zero]
    · exact coeff_eq_zero_of_natDegree_lt (by omega)

/-- Uniqueness in a rectangular window: no CRT on coprime moduli is assumed.
    If the displayed pair agrees on V_n, then the finite parts are equal
    globally and the upper parts are equal on V_n. -/
theorem window_unique {n r : ℕ} (hn : r + r ≤ n)
    {E D : K[X]} (he : E.Monic) (hd : D.Monic)
    (hle : E.natDegree ≤ r) (hld : D.natDegree ≤ r)
    {f g u v : K[X] →ₗ[K] K} (hf : Through E f) (hg : Through D g)
    (hu : ∀ A : K[X], A.natDegree < r + E.natDegree → u A = 0)
    (hv : ∀ A : K[X], A.natDegree < r + D.natDegree → v A = 0)
    (h : ∀ A : K[X], A.natDegree < n → f A + u A = g A + v A) :
    f = g ∧ ∀ A : K[X], A.natDegree < n → u A = v A := by
  have hfg : f = g := by
    apply LinearMap.ext
    intro A
    have hw := dvd_modByMonic_sub A (E*D)
    rw [← hf _ _ (dvd_trans (dvd_mul_right E D) hw),
        ← hg _ _ (dvd_trans (dvd_mul_left D E) hw)]
    rcases rem_small A (he.mul hd) with hz | ht
    · rw [hz, map_zero, map_zero]
    · have h1 := natDegree_mul_le (p := E) (q := D)
      have h2 := h (A %ₘ (E*D)) (by omega)
      rwa [hu _ (by omega), hv _ (by omega), add_zero, add_zero] at h2
  refine ⟨hfg, ?_⟩
  intro A ha
  have ha' := h A ha
  rw [hfg] at ha'
  exact add_left_cancel ha'

theorem primitive_unique {E D : K[X]} {f g : K[X] →ₗ[K] K}
    (hf : Primitive E f) (hg : Primitive D g) (h : f = g) : E = D := by
  subst g
  exact eq_of_monic_of_associated hf.1 hg.1
    (associated_of_dvd_dvd (hf.2.2 D hg.2.1) (hg.2.2 E hf.2.1))

theorem through_iff (E : K[X]) (f : K[X] →ₗ[K] K) :
    Through E f ↔ ∀ Z : K[X], f (E*Z) = 0 := by
  constructor
  · intro h Z
    have hz := h (E*Z) 0 (by rw [sub_zero]; exact dvd_mul_right _ _)
    rwa [map_zero] at hz
  · intro h A B hab
    obtain ⟨Z, hz⟩ := hab
    apply sub_eq_zero.mp
    rw [← map_sub, hz]
    exact h Z

/-- There is a minimal finite modulus, not merely an annihilator.
    The modulus is monic and divides every other modulus, even nonmonic ones. -/
theorem primitive_exists {D : K[X]} {f : K[X] →ₗ[K] K}
    (hd : D.Monic) (hf : Through D f) :
    ∃ E : K[X], Primitive E f ∧ E.natDegree ≤ D.natDegree := by
  classical
  let good : ℕ → Prop := fun l => ∃ A : K[X], A ≠ 0 ∧ Through A f ∧ A.natDegree = l
  have hs : ∃ l, good l := ⟨_, D, hd.ne_zero, hf, rfl⟩
  obtain ⟨A, ha, hfa, hn⟩ := Nat.find_spec hs
  let E := A * C A.leadingCoeff⁻¹
  have hm : E.Monic := monic_mul_leadingCoeff_inv ha
  have he : Through E f := by
    intro x y hxy
    exact hfa x y (dvd_trans (dvd_mul_right _ _) hxy)
  have hle : E.natDegree ≤ A.natDegree := natDegree_mul_C_le _ _
  have hmin : ∀ B : K[X], Through B f → E ∣ B := by
    intro B hb
    have hr : Through (B %ₘ E) f := by
      rw [through_iff]
      intro Z
      rw [modByMonic_eq_sub_mul_div, sub_mul, mul_assoc, map_sub,
        (through_iff B f).mp hb Z, (through_iff E f).mp he, sub_zero]
    apply (modByMonic_eq_zero_iff_dvd hm).mp
    by_cases hzero : B %ₘ E = 0
    · exact hzero
    · have hlt := (rem_small B hm).resolve_left hzero
      have hg : good (B %ₘ E).natDegree := ⟨_, hzero, hr, rfl⟩
      have hw := Nat.find_min' hs hg
      omega
  exact ⟨E, ⟨hm, he, hmin⟩, hm.natDegree_le_of_dvd hd.ne_zero (hmin D hf)⟩

/-- Existence and uniqueness of the primitive modulus and the finite linear
part, and uniqueness of the top part on the actual n-digit domain. -/
theorem primitive_window [Fintype K] (n r : ℕ) (hn : r+r ≤ n)
    (θ : K[X] →ₗ[K] K) :
    ∃ (E : K[X]) (f u : K[X] →ₗ[K] K), Primitive E f ∧ E.natDegree ≤ r ∧
      (∀ A : K[X], A.natDegree < r + E.natDegree → u A = 0) ∧ θ = f + u ∧
      ∀ (D : K[X]) (g v : K[X] →ₗ[K] K), Primitive D g → D.natDegree ≤ r →
        (∀ A : K[X], A.natDegree < r + D.natDegree → v A = 0) →
        (∀ A : K[X], A.natDegree < n → θ A = g A + v A) →
        E = D ∧ f = g ∧ ∀ A : K[X], A.natDegree < n → u A = v A := by
  obtain ⟨L,f,u,hl,hld,hf,hu,hs⟩ := rectangular_split r θ
  obtain ⟨E,he,hel⟩ := primitive_exists hl hf
  have he' := hel.trans hld
  have hut : ∀ A : K[X], A.natDegree < r + E.natDegree → u A = 0 :=
    fun A h => hu A (by omega)
  refine ⟨E,f,u,he,he',hut,hs,?_⟩
  intro D g v hd hdd hv hvv
  rw [hs] at hvv
  have heq := window_unique hn he.1 hd.1 he' hdd he.2.1 hd.2.1 hut hv hvv
  exact ⟨primitive_unique he hd heq.1, heq⟩

end
end HalfConductor
#print axioms HalfConductor.monic_annihilator
#print axioms HalfConductor.same_fiber
#print axioms HalfConductor.half_depth
