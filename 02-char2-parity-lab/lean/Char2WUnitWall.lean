/-
Char2WUnitWall.lean
Author: nap

Standalone Lean 4.36.0 formalization of:
  1. The W-unit Part58 pointwise & filtered sum identity (`Λ = G_le + G_gt`)
  2. Lossless prime-pair restriction under any W-unit predicate `good`
  3. Exact Semiprime Upper-Wall Negativity (`G_gt(P*Q) < 0`) and `(Ω=2, Ω=2)` Positivity
-/

import Mathlib.Data.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

namespace Char2WUnitWall

section RingIdentity

variable {R : Type*} [CommRing R]

/-- 1. Pointwise Part58 algebraic split for `Λ = G_le + G_gt`. -/
theorem wUnit_part58_pointwise (Λ G_le G_gt Λ' G_le' G_gt' : R)
    (h1 : Λ = G_le + G_gt) (h2 : Λ' = G_le' + G_gt') :
    Λ * Λ' = (Λ * G_le' + G_le * Λ' - G_le * G_le') + G_gt * G_gt' := by
  rw [h1, h2]
  ring

/-- 2. Filtered sum Part58 identity on any `W`-unit subset `S.filter good`. -/
theorem wUnit_part58_sum_identity {α : Type*} (S : Finset α) (good : α → Prop) [DecidablePred good]
    (shift : α → α) (Λ G_le G_gt : α → R)
    (hdecomp : ∀ x, Λ x = G_le x + G_gt x) :
    (∑ x ∈ S.filter good, Λ x * Λ (shift x)) =
      (∑ x ∈ S.filter good, (Λ x * G_le (shift x) + G_le x * Λ (shift x) - G_le x * G_le (shift x))) +
      (∑ x ∈ S.filter good, G_gt x * G_gt (shift x)) := by
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro x _
  exact wUnit_part58_pointwise (Λ x) (G_le x) (G_gt x)
    (Λ (shift x)) (G_le (shift x)) (G_gt (shift x)) (hdecomp x) (hdecomp (shift x))

/-- 3. Lossless prime-pair preservation when `good` contains all target prime pairs. -/
theorem wUnit_prime_pair_lossless {α : Type*} (S : Finset α)
    (good isPrimePair : α → Prop) [DecidablePred good] [DecidablePred isPrimePair]
    (hcover : ∀ x ∈ S, isPrimePair x → good x) (w : α → R) :
    (∑ x ∈ S.filter isPrimePair, w x) =
      ∑ x ∈ (S.filter good).filter isPrimePair, w x := by
  congr 1
  ext x
  simp only [Finset.mem_filter]
  constructor
  · intro ⟨hxS, hpx⟩
    exact ⟨⟨hxS, hcover x hxS hpx⟩, hpx⟩
  · intro ⟨⟨hxS, _⟩, hpx⟩
    exact ⟨hxS, hpx⟩

end RingIdentity

section SemiprimeWall

/-- Exact upper-wall weight `G_gt` on a squarefree semiprime `f = P * Q` with factor weights
`wp, wq > 0` (`wp = deg P`, `wq = deg Q` in `F_q[T]`, or `log p`, `log q` in `Z`) when
cut at threshold `L`: divisor `1` lies at `0 ≤ L`, `P*Q` carries cofactor weight `0`, and
singletons `P`, `Q` contribute when strictly above `L`. -/
noncomputable def semiprimeGgt (inUpperP inUpperQ : Bool) (wp wq : ℝ) : ℝ :=
  (if inUpperP then -wq else 0) + (if inUpperQ then -wp else 0)

/-- 4. Whenever at least one factor of a semiprime exceeds the wall threshold `L`,
its upper-wall weight `G_gt(P*Q)` is strictly negative. -/
theorem semiprime_Ggt_neg {inUpperP inUpperQ : Bool} {wp wq : ℝ}
    (hwp : 0 < wp) (hwq : 0 < wq) (hcut : inUpperP = true ∨ inUpperQ = true) :
    semiprimeGgt inUpperP inUpperQ wp wq < 0 := by
  unfold semiprimeGgt
  cases inUpperP <;> cases inUpperQ <;> simp_all
  linarith

/-- 5. Every `(Ω=2, Ω=2)` pair of such semiprimes gives a strictly positive product
`0 < G_gt(f) * G_gt(g)` on the upper single wall `T_>^W`. -/
theorem semiprime_pair_pos {p1 q1 p2 q2 : Bool} {wp1 wq1 wp2 wq2 : ℝ}
    (hwp1 : 0 < wp1) (hwq1 : 0 < wq1) (hwp2 : 0 < wp2) (hwq2 : 0 < wq2)
    (hcut1 : p1 = true ∨ q1 = true) (hcut2 : p2 = true ∨ q2 = true) :
    0 < semiprimeGgt p1 q1 wp1 wq1 * semiprimeGgt p2 q2 wp2 wq2 := by
  have h1 := semiprime_Ggt_neg hwp1 hwq1 hcut1
  have h2 := semiprime_Ggt_neg hwp2 hwq2 hcut2
  exact mul_pos_of_neg_of_neg h1 h2

end SemiprimeWall

end Char2WUnitWall

#print axioms Char2WUnitWall.wUnit_part58_pointwise
#print axioms Char2WUnitWall.wUnit_part58_sum_identity
#print axioms Char2WUnitWall.wUnit_prime_pair_lossless
#print axioms Char2WUnitWall.semiprime_Ggt_neg
#print axioms Char2WUnitWall.semiprime_pair_pos
