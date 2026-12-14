/-
Char2HasseParity.lean
Author: nap

Standalone Lean 4.36.0 formalization of the Characteristic-2 Universal Hasse-e_2
Berlekamp Root Identity, 3-root cancellation, 4-root pairing sum, binomial mod-2
periodicity, and root-level Log-Trace Reciprocity.
-/

import Mathlib.Algebra.CharP.Two
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Sort
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.Tactic

namespace Char2HasseParity

section Char2Field

variable {K : Type*} [Field K] [CharP K 2]

private lemma add_ne_zero_of_ne {x y : K} (h : x ≠ y) : x + y ≠ 0 := by
  intro h0
  apply h
  calc
    x = x + (y + y) := by rw [CharTwo.add_self_eq_zero, add_zero]
    _ = (x + y) + y := by ring
    _ = y := by rw [h0, zero_add]

private lemma pair_ratio_sum {x y : K} (hxy : x ≠ y) :
    x / (x + y) + y / (y + x) = 1 := by
  have h1 : x + y ≠ 0 := add_ne_zero_of_ne hxy
  have h2 : y + x ≠ 0 := by rw [add_comm]; exact h1
  field_simp [h1, h2]
  ring

private lemma pair_ratio_prod {x y : K} (hxy : x ≠ y) :
    (x / (x + y)) * (y / (y + x)) = (x * y) / (x + y) ^ 2 := by
  have h1 : x + y ≠ 0 := add_ne_zero_of_ne hxy
  have h2 : y + x ≠ 0 := by rw [add_comm]; exact h1
  field_simp [h1, h2]
  ring

/-- 1. Three-root cancellation in characteristic 2: for every pair `{a, b}` and
third distinct root `c`, the three non-diagonal length-2 Berlekamp contributions sum to `0`. -/
theorem char2_3root_cancel {a b c : K} (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c) :
    (a / (a + b)) * (b / (b + c)) +
    (a / (a + c)) * (b / (b + a)) +
    (a / (a + c)) * (b / (b + c)) = 0 := by
  have h1 : a + b ≠ 0 := add_ne_zero_of_ne hab
  have h2 : a + c ≠ 0 := add_ne_zero_of_ne hac
  have h3 : b + c ≠ 0 := add_ne_zero_of_ne hbc
  have h4 : b + a ≠ 0 := by rw [add_comm]; exact h1
  field_simp [h1, h2, h3, h4]
  rw [mul_zero]
  have htwo : (2 : K) = 0 := CharTwo.two_eq_zero
  have hfour : (4 : K) = 0 := by
    calc (4 : K) = (2 : K) * 2 := by norm_num
         _ = 0 := by rw [htwo, zero_mul]
  ring_nf
  simp [htwo, hfour]

/-- 2. Four-root pairing sum in characteristic 2: the three partitions of a 4-element
root set into two pairs each yield `1 * 1 = 1`, summing to `1 + 1 + 1 = 1`. -/
theorem char2_4root_pairing_sum {a b c d : K}
    (hab : a ≠ b) (hac : a ≠ c) (had : a ≠ d)
    (hbc : b ≠ c) (hbd : b ≠ d) (hcd : c ≠ d) :
    (a / (a + b) + b / (b + a)) * (c / (c + d) + d / (d + c)) +
    (a / (a + c) + c / (c + a)) * (b / (b + d) + d / (d + b)) +
    (a / (a + d) + d / (d + a)) * (b / (b + c) + c / (c + b)) = 1 := by
  rw [pair_ratio_sum hab, pair_ratio_sum hcd,
      pair_ratio_sum hac, pair_ratio_sum hbd,
      pair_ratio_sum had, pair_ratio_sum hbc]
  simp only [mul_one]
  rw [add_assoc, CharTwo.add_self_eq_zero, add_zero]

noncomputable def berlekampEig {n : ℕ} (r : Fin n → K) (i : Fin n) : K :=
  ∑ u ∈ Finset.univ.filter (fun u => u ≠ i), r i / (r i + r u)

noncomputable def e2RootProd {n : ℕ} (r : Fin n → K) : K :=
  ∑ i : Fin n, ∑ j ∈ Finset.univ.filter (fun j => i < j),
    berlekampEig r i * berlekampEig r j

noncomputable def betaRoots {n : ℕ} (r : Fin n → K) : K :=
  ∑ i : Fin n, ∑ j ∈ Finset.univ.filter (fun j => i < j),
    (r i * r j) / (r i + r j) ^ 2

private noncomputable def rootQuadTerm {n : ℕ} (r : Fin n → K) (i j u v : Fin n) : K :=
  (r i / (r i + r u)) * (r j / (r j + r v))

private lemma berlekampEig_pair_split {n : ℕ} (r : Fin n → K) (hr : Function.Injective r)
    {i j : Fin n} (hij : i < j) :
    berlekampEig r i * berlekampEig r j =
      (r i * r j) / (r i + r j) ^ 2 +
      ∑ u ∈ Finset.univ.filter (fun u => u ≠ i ∧ u ≠ j),
        ∑ v ∈ Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u),
          rootQuadTerm r i j u v := by
  have hij_ne : i ≠ j := ne_of_lt hij
  have hdiag : rootQuadTerm r i j j i = (r i * r j) / (r i + r j) ^ 2 :=
    pair_ratio_prod (hr.ne hij_ne)
  unfold berlekampEig
  rw [Finset.sum_mul]
  simp_rw [Finset.mul_sum]
  change (∑ u ∈ Finset.univ.filter (fun u => u ≠ i),
      ∑ v ∈ Finset.univ.filter (fun v => v ≠ j), rootQuadTerm r i j u v) = _
  have hu_split : Finset.univ.filter (fun u => u ≠ i) =
      insert j (Finset.univ.filter (fun u => u ≠ i ∧ u ≠ j)) := by
    ext u
    simp only [Finset.mem_insert, Finset.mem_filter, Finset.mem_univ, true_and]
    by_cases hu : u = j <;> simp [hu, hij_ne.symm]
  have hj_not : j ∉ Finset.univ.filter (fun u => u ≠ i ∧ u ≠ j) := by simp
  rw [hu_split, Finset.sum_insert hj_not]
  have hv_split_j : Finset.univ.filter (fun v => v ≠ j) =
      insert i (Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j)) := by
    ext v
    simp only [Finset.mem_insert, Finset.mem_filter, Finset.mem_univ, true_and]
    by_cases hv : v = i <;> simp [hv, hij_ne]
  have hi_not : i ∉ Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j) := by simp
  have hj_branch :
      (∑ v ∈ Finset.univ.filter (fun v => v ≠ j), rootQuadTerm r i j j v) =
        (r i * r j) / (r i + r j) ^ 2 +
        ∑ v ∈ Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j), rootQuadTerm r i j j v := by
    rw [hv_split_j, Finset.sum_insert hi_not, hdiag]
  rw [hj_branch]
  have hinner_split : ∀ u ∈ Finset.univ.filter (fun u => u ≠ i ∧ u ≠ j),
      (∑ v ∈ Finset.univ.filter (fun v => v ≠ j), rootQuadTerm r i j u v) =
        rootQuadTerm r i j u i + rootQuadTerm r i j u u +
        ∑ v ∈ Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u), rootQuadTerm r i j u v := by
    intro u hu
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hu
    have hsplit : Finset.univ.filter (fun v => v ≠ j) =
        insert i (insert u (Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u))) := by
      ext v
      simp only [Finset.mem_insert, Finset.mem_filter, Finset.mem_univ, true_and]
      by_cases h1 : v = i <;> by_cases h2 : v = u <;> simp [h1, h2, hij_ne, hu.2]
    have h1 : i ∉ insert u (Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u)) := by
      simp [hu.1.symm]
    have h2 : u ∉ Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u) := by simp
    rw [hsplit, Finset.sum_insert h1, Finset.sum_insert h2, add_assoc]
  rw [Finset.sum_congr rfl hinner_split]
  simp_rw [Finset.sum_add_distrib]
  have hcancel :
      ∑ k ∈ Finset.univ.filter (fun k => k ≠ i ∧ k ≠ j),
        (rootQuadTerm r i j j k + (rootQuadTerm r i j k i + rootQuadTerm r i j k k)) = 0 := by
    apply Finset.sum_eq_zero
    intro k hk
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hk
    have h3 := char2_3root_cancel (hr.ne hij_ne) (hr.ne hk.1.symm) (hr.ne hk.2.symm)
    unfold rootQuadTerm
    linear_combination h3
  have hcomb :
      ∑ k ∈ Finset.univ.filter (fun k => k ≠ i ∧ k ≠ j), rootQuadTerm r i j j k +
      (∑ k ∈ Finset.univ.filter (fun k => k ≠ i ∧ k ≠ j), rootQuadTerm r i j k i +
       ∑ k ∈ Finset.univ.filter (fun k => k ≠ i ∧ k ≠ j), rootQuadTerm r i j k k) = 0 := by
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact hcancel
  have hcomb' :
      ∑ k ∈ Finset.univ.filter (fun k => k ≠ i ∧ k ≠ j), rootQuadTerm r i j j k +
      (∑ k ∈ Finset.univ.filter (fun k => k ≠ i ∧ k ≠ j), rootQuadTerm r i j k i +
       ∑ k ∈ Finset.univ.filter (fun k => k ≠ i ∧ k ≠ j), rootQuadTerm r i j k k +
       ∑ u ∈ Finset.univ.filter (fun u => u ≠ i ∧ u ≠ j),
         ∑ v ∈ Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u),
           rootQuadTerm r i j u v) =
      ∑ u ∈ Finset.univ.filter (fun u => u ≠ i ∧ u ≠ j),
        ∑ v ∈ Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u),
          rootQuadTerm r i j u v := by
    calc
      _ = (∑ k ∈ Finset.univ.filter (fun k => k ≠ i ∧ k ≠ j), rootQuadTerm r i j j k +
            (∑ k ∈ Finset.univ.filter (fun k => k ≠ i ∧ k ≠ j), rootQuadTerm r i j k i +
             ∑ k ∈ Finset.univ.filter (fun k => k ≠ i ∧ k ≠ j), rootQuadTerm r i j k k)) +
            ∑ u ∈ Finset.univ.filter (fun u => u ≠ i ∧ u ≠ j),
              ∑ v ∈ Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u),
                rootQuadTerm r i j u v := by ring
      _ = _ := by rw [hcomb, zero_add]
  rw [add_assoc, hcomb']

private lemma fin4_quad_sum {r4 : Fin 4 → K} (hr4 : Function.Injective r4) :
    (∑ i : Fin 4, ∑ j ∈ Finset.univ.filter (fun j => i < j),
      ∑ u ∈ Finset.univ.filter (fun u => u ≠ i ∧ u ≠ j),
        ∑ v ∈ Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u),
          rootQuadTerm r4 i j u v) = 1 := by
  have h4 := char2_4root_pairing_sum
    (hr4.ne (by decide : (0 : Fin 4) ≠ 1))
    (hr4.ne (by decide : (0 : Fin 4) ≠ 2))
    (hr4.ne (by decide : (0 : Fin 4) ≠ 3))
    (hr4.ne (by decide : (1 : Fin 4) ≠ 2))
    (hr4.ne (by decide : (1 : Fin 4) ≠ 3))
    (hr4.ne (by decide : (2 : Fin 4) ≠ 3))
  simp_rw [Finset.sum_filter]
  simp only [Fin.sum_univ_four]
  norm_num [Fin.lt_def, Fin.ext_iff]
  unfold rootQuadTerm
  have h10 : r4 1 + r4 0 = r4 0 + r4 1 := add_comm _ _
  have h20 : r4 2 + r4 0 = r4 0 + r4 2 := add_comm _ _
  have h30 : r4 3 + r4 0 = r4 0 + r4 3 := add_comm _ _
  have h21 : r4 2 + r4 1 = r4 1 + r4 2 := add_comm _ _
  have h31 : r4 3 + r4 1 = r4 1 + r4 3 := add_comm _ _
  have h32 : r4 3 + r4 2 = r4 2 + r4 3 := add_comm _ _
  rw [h10, h20, h30, h21, h31, h32] at h4 ⊢
  linear_combination h4

private lemma four_card_regroup {n : ℕ} (r : Fin n → K) (hr : Function.Injective r)
    (s : Finset (Fin n)) (hs : s.card = 4) :
    (∑ i ∈ s, ∑ j ∈ s.filter (fun j => i < j),
      ∑ u ∈ s.filter (fun u => u ≠ i ∧ u ≠ j),
        ∑ v ∈ s.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u),
          rootQuadTerm r i j u v) = 1 := by
  let e : Fin 4 ↪o Fin n := s.orderEmbOfFin hs
  have hs_eq : s = Finset.image e Finset.univ := by
    apply Eq.symm
    apply Finset.eq_of_subset_of_card_le
    · intro x hx
      rw [Finset.mem_image] at hx
      rcases hx with ⟨k, _, rfl⟩
      exact Finset.orderEmbOfFin_mem s hs k
    · rw [Finset.card_image_of_injective _ e.injective, Finset.card_fin, hs]
  have hsum := fin4_quad_sum (hr.comp e.injective)
  rw [← hsum, hs_eq]
  rw [Finset.sum_image (fun x _ y _ hxy => e.injective hxy)]
  apply Finset.sum_congr rfl
  intro i _
  have hj_eq : (Finset.image e Finset.univ).filter (fun j => e i < j) =
      Finset.image e (Finset.univ.filter (fun j => i < j)) := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨⟨k, rfl⟩, hk⟩
      exact ⟨k, e.lt_iff_lt.mp hk, rfl⟩
    · rintro ⟨k, hk, rfl⟩
      exact ⟨⟨k, rfl⟩, e.lt_iff_lt.mpr hk⟩
  rw [hj_eq, Finset.sum_image (fun x _ y _ hxy => e.injective hxy)]
  apply Finset.sum_congr rfl
  intro j _
  have hu_eq : (Finset.image e Finset.univ).filter (fun u => u ≠ e i ∧ u ≠ e j) =
      Finset.image e (Finset.univ.filter (fun u => u ≠ i ∧ u ≠ j)) := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨⟨k, rfl⟩, hki, hkj⟩
      exact ⟨k, ⟨fun h => hki (congrArg e h), fun h => hkj (congrArg e h)⟩, rfl⟩
    · rintro ⟨k, ⟨hki, hkj⟩, rfl⟩
      exact ⟨⟨k, rfl⟩, e.injective.ne hki, e.injective.ne hkj⟩
  rw [hu_eq, Finset.sum_image (fun x _ y _ hxy => e.injective hxy)]
  apply Finset.sum_congr rfl
  intro u _
  have hv_eq : (Finset.image e Finset.univ).filter (fun v => v ≠ e i ∧ v ≠ e j ∧ v ≠ e u) =
      Finset.image e (Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u)) := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨⟨k, rfl⟩, hki, hkj, hku⟩
      exact ⟨k, ⟨fun h => hki (congrArg e h), fun h => hkj (congrArg e h), fun h => hku (congrArg e h)⟩, rfl⟩
    · rintro ⟨k, ⟨hki, hkj, hku⟩, rfl⟩
      exact ⟨⟨k, rfl⟩, e.injective.ne hki, e.injective.ne hkj, e.injective.ne hku⟩
  rw [hv_eq, Finset.sum_image (fun x _ y _ hxy => e.injective hxy)]
  rfl

private lemma card_four_of_pairwise {α : Type*} [DecidableEq α] {i j u v : α}
    (hij : i ≠ j) (hiu : i ≠ u) (hiv : i ≠ v)
    (hju : j ≠ u) (hjv : j ≠ v) (huv : u ≠ v) :
    ({i, j, u, v} : Finset α).card = 4 := by
  have h1 : i ∉ ({j, u, v} : Finset α) := by simp [hij, hiu, hiv]
  have h2 : j ∉ ({u, v} : Finset α) := by simp [hju, hjv]
  have h3 : u ∉ ({v} : Finset α) := by simp [huv]
  rw [Finset.card_insert_of_notMem h1, Finset.card_insert_of_notMem h2,
      Finset.card_insert_of_notMem h3, Finset.card_singleton]

/-- 3. Universal Hasse-`e_2` Berlekamp Root Identity in characteristic 2:
for any `n` distinct roots `r : Fin n → K`, the second elementary symmetric invariant
`e_2(M_g)` evaluated at the Berlekamp eigenvalues satisfies `e_2 = β(r) + C(n, 4)`. -/
theorem char2_e2_berlekamp_root_identity {n : ℕ} (r : Fin n → K) (hr : Function.Injective r) :
    e2RootProd r = betaRoots r + ((Nat.choose n 4 : ℕ) : K) := by
  unfold e2RootProd betaRoots
  have hpair : ∀ i : Fin n, ∀ j ∈ Finset.univ.filter (fun j => i < j),
      berlekampEig r i * berlekampEig r j =
        (r i * r j) / (r i + r j) ^ 2 +
        ∑ u ∈ Finset.univ.filter (fun u => u ≠ i ∧ u ≠ j),
          ∑ v ∈ Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u),
            rootQuadTerm r i j u v := by
    intro i j hj
    exact berlekampEig_pair_split r hr (Finset.mem_filter.mp hj).2
  have hsum1 :
      ∑ i : Fin n, ∑ j ∈ Finset.univ.filter (fun j => i < j),
        berlekampEig r i * berlekampEig r j =
      (∑ i : Fin n, ∑ j ∈ Finset.univ.filter (fun j => i < j),
        (r i * r j) / (r i + r j) ^ 2) +
      ∑ i : Fin n, ∑ j ∈ Finset.univ.filter (fun j => i < j),
        ∑ u ∈ Finset.univ.filter (fun u => u ≠ i ∧ u ≠ j),
          ∑ v ∈ Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u),
            rootQuadTerm r i j u v := by
    simp_rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    exact Finset.sum_congr rfl (hpair i)
  rw [hsum1]
  congr 1
  let T : Finset (Σ i : Fin n, Σ j : Fin n, Σ u : Fin n, Fin n) :=
    (Finset.univ : Finset (Fin n)).sigma fun i =>
      (Finset.univ.filter (fun j => i < j)).sigma fun j =>
        (Finset.univ.filter (fun u => u ≠ i ∧ u ≠ j)).sigma fun u =>
          Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u)
  have hT_eq :
      (∑ i : Fin n, ∑ j ∈ Finset.univ.filter (fun j => i < j),
        ∑ u ∈ Finset.univ.filter (fun u => u ≠ i ∧ u ≠ j),
          ∑ v ∈ Finset.univ.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u),
            rootQuadTerm r i j u v) =
      ∑ x ∈ T, rootQuadTerm r x.1 x.2.1 x.2.2.1 x.2.2.2 := by
    dsimp only [T]
    simp only [Finset.sum_sigma']
  rw [hT_eq]
  let φ : (Σ i : Fin n, Σ j : Fin n, Σ u : Fin n, Fin n) → Finset (Fin n) :=
    fun x => ({x.1, x.2.1, x.2.2.1, x.2.2.2} : Finset (Fin n))
  have hmaps : ∀ x ∈ T, φ x ∈ (Finset.univ : Finset (Fin n)).powersetCard 4 := by
    intro ⟨i, j, u, v⟩ hx
    simp only [T, Finset.mem_sigma, Finset.mem_filter, Finset.mem_univ, true_and] at hx
    rcases hx with ⟨hij, ⟨hui, huj⟩, ⟨hvi, hvj, hvu⟩⟩
    rw [Finset.mem_powersetCard]
    refine ⟨Finset.subset_univ _, ?_⟩
    exact card_four_of_pairwise (ne_of_lt hij) hui.symm hvi.symm huj.symm hvj.symm hvu.symm
  rw [← Finset.sum_fiberwise_of_maps_to hmaps]
  have hfib : ∀ s ∈ (Finset.univ : Finset (Fin n)).powersetCard 4,
      (∑ x ∈ T.filter (fun x => φ x = s), rootQuadTerm r x.1 x.2.1 x.2.2.1 x.2.2.2) = 1 := by
    intro s hs
    have hs_card : s.card = 4 := (Finset.mem_powersetCard.mp hs).2
    let Ts : Finset (Σ i : Fin n, Σ j : Fin n, Σ u : Fin n, Fin n) :=
      s.sigma fun i =>
        (s.filter (fun j => i < j)).sigma fun j =>
          (s.filter (fun u => u ≠ i ∧ u ≠ j)).sigma fun u =>
            s.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u)
    have hset : T.filter (fun x => φ x = s) = Ts := by
      ext ⟨i, j, u, v⟩
      simp only [T, Ts, φ, Finset.mem_filter, Finset.mem_sigma, Finset.mem_univ, true_and]
      constructor
      · rintro ⟨⟨hij, ⟨hui, huj⟩, ⟨hvi, hvj, hvu⟩⟩, rfl⟩
        refine ⟨by simp, ⟨by simp, hij⟩, ⟨⟨by simp, hui, huj⟩, ⟨by simp, hvi, hvj, hvu⟩⟩⟩
      · rintro ⟨hi, ⟨hj, hij⟩, ⟨⟨hu, hui, huj⟩, ⟨hv, hvi, hvj, hvu⟩⟩⟩
        refine ⟨⟨hij, ⟨hui, huj⟩, ⟨hvi, hvj, hvu⟩⟩, ?_⟩
        apply Finset.eq_of_subset_of_card_le
        · intro z hz
          simp only [Finset.mem_insert, Finset.mem_singleton] at hz
          rcases hz with rfl | rfl | rfl | rfl <;> assumption
        · rw [hs_card]
          exact le_of_eq (card_four_of_pairwise (ne_of_lt hij) hui.symm hvi.symm huj.symm hvj.symm hvu.symm).symm
    rw [hset]
    have hunfold :
        (∑ x ∈ Ts, rootQuadTerm r x.1 x.2.1 x.2.2.1 x.2.2.2) =
        ∑ i ∈ s, ∑ j ∈ s.filter (fun j => i < j),
          ∑ u ∈ s.filter (fun u => u ≠ i ∧ u ≠ j),
            ∑ v ∈ s.filter (fun v => v ≠ i ∧ v ≠ j ∧ v ≠ u),
              rootQuadTerm r i j u v := by
      dsimp only [Ts]
      simp only [Finset.sum_sigma']
    rw [hunfold]
    exact four_card_regroup r hr s hs_card
  rw [Finset.sum_congr rfl hfib, Finset.sum_const, Finset.card_powersetCard,
      Finset.card_fin, nsmul_eq_mul, mul_one]

/-- 5. Root-level Characteristic-2 Log-Trace Reciprocity: for disjoint finite sets
`sP` and `sQ` of distinct roots, `[sP, sQ]_2 + [sQ, sP]_2 = |sP| * |sQ| (mod 2)`. -/
noncomputable def logTracePair (sP sQ : Finset K) : K :=
  ∑ a ∈ sP, ∑ b ∈ sQ, a / (a + b)

theorem char2_log_trace_reciprocity_roots {sP sQ : Finset K} (hdisj : Disjoint sP sQ) :
    logTracePair sP sQ + logTracePair sQ sP = ((sP.card * sQ.card : ℕ) : K) := by
  unfold logTracePair
  rw [Finset.sum_comm (s := sQ) (t := sP), ← Finset.sum_add_distrib]
  have hinner : ∀ a ∈ sP,
      (∑ b ∈ sQ, a / (a + b)) + (∑ b ∈ sQ, b / (b + a)) = (sQ.card : K) := by
    intro a ha
    rw [← Finset.sum_add_distrib]
    have hterm : ∀ b ∈ sQ, a / (a + b) + b / (b + a) = (1 : K) := by
      intro b hb
      have hab : a ≠ b := fun h => Finset.disjoint_left.mp hdisj ha (h ▸ hb)
      exact pair_ratio_sum hab
    rw [Finset.sum_congr rfl hterm, Finset.sum_const, nsmul_eq_mul, mul_one]
  rw [Finset.sum_congr rfl hinner, Finset.sum_const, nsmul_eq_mul]
  push_cast
  ring

end Char2Field

private lemma choose_add_four (m : ℕ) :
    Nat.choose (m + 4) 4 =
      Nat.choose m 4 + 4 * Nat.choose m 3 + 6 * Nat.choose m 2 + 4 * Nat.choose m 1 + 1 := by
  have s1 : ∀ n k, Nat.choose (n + 1) (k + 1) = Nat.choose n k + Nat.choose n (k + 1) :=
    Nat.choose_succ_succ
  have h0 : ∀ n, Nat.choose n 0 = 1 := Nat.choose_zero_right
  calc
    Nat.choose (m + 4) 4
        = Nat.choose (m + 3) 3 + Nat.choose (m + 3) 4 := s1 (m + 3) 3
    _ = (Nat.choose (m + 2) 2 + Nat.choose (m + 2) 3) +
        (Nat.choose (m + 2) 3 + Nat.choose (m + 2) 4) := by
          rw [s1 (m + 2) 2, s1 (m + 2) 3]
    _ = (Nat.choose (m + 1) 1 + Nat.choose (m + 1) 2) +
        2 * (Nat.choose (m + 1) 2 + Nat.choose (m + 1) 3) +
        (Nat.choose (m + 1) 3 + Nat.choose (m + 1) 4) := by
          rw [s1 (m + 1) 1, s1 (m + 1) 2, s1 (m + 1) 3]; ring
    _ = (Nat.choose m 0 + Nat.choose m 1) +
        3 * (Nat.choose m 1 + Nat.choose m 2) +
        3 * (Nat.choose m 2 + Nat.choose m 3) +
        (Nat.choose m 3 + Nat.choose m 4) := by
          rw [s1 m 0, s1 m 1, s1 m 2, s1 m 3]; ring
    _ = Nat.choose m 4 + 4 * Nat.choose m 3 + 6 * Nat.choose m 2 + 4 * Nat.choose m 1 + 1 := by
          rw [h0 m]; ring

/-- 4. Exact mod-2 periodicity of `C(d, 4)`: `C(d, 4) % 2 = (d / 4) % 2`. -/
theorem char2_binom_four_mod_two : ∀ d : ℕ, Nat.choose d 4 % 2 = (d / 4) % 2
  | 0 => by decide
  | 1 => by decide
  | 2 => by decide
  | 3 => by decide
  | m + 4 => by
    have ih := char2_binom_four_mod_two m
    have hc := choose_add_four m
    omega

end Char2HasseParity

#print axioms Char2HasseParity.char2_3root_cancel
#print axioms Char2HasseParity.char2_4root_pairing_sum
#print axioms Char2HasseParity.char2_e2_berlekamp_root_identity
#print axioms Char2HasseParity.char2_binom_four_mod_two
#print axioms Char2HasseParity.char2_log_trace_reciprocity_roots
