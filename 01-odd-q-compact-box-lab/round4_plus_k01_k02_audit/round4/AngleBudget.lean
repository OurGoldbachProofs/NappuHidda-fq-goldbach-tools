import Init

/-!
All variables below are integer degrees, not real norms. These theorems
verify the pruning and threshold arithmetic of Angles.md, not cancellation.
-/
namespace AngleBudget
set_option exponentiation.threshold 500

def wedge (k e c : Int) : Prop :=
  0 < k ∧ 0 ≤ e ∧ e ≤ 182*k ∧ e ≤ c ∧ c ≤ 218*k ∧ 382*k < e+c

def dataOK (e h v z p t : Int) : Prop :=
  0 ≤ h ∧ h ≤ v ∧ 0 ≤ z ∧ 0 ≤ p ∧ p ≤ e-h ∧ 0 ≤ t

def cut (k e c : Int) := 2*(e+c-382*k)

def credit (e c h v z p t : Int) :=
  z + 2*v + 2*(e-h-p) + max (c-e-2*t) 0

def saving (k e c h v z p t : Int) :=
  2*(400*k-e-c) + credit e c h v z p t

theorem full_iff (k e c h v z p t : Int) :
    36*k ≤ saving k e c h v z p t ↔ cut k e c ≤ credit e c h v z p t := by
  unfold saving cut
  omega

theorem retained {k e c h v z p t : Int}
    (hw : wedge k e c) (hd : dataOK e h v z p t)
    (hu : saving k e c h v z p t < 36*k) :
    0 ≤ saving k e c h v z p t ∧ 2*v+z < cut k e c ∧
    z < 36*k ∧ 2*p > 2*(382*k-c) + z ∧ 2*p > 328*k+z ∧
    2*t > 2*(e-p)+z ∧ h < 18*k := by
  unfold wedge at hw
  unfold dataOK at hd
  unfold saving credit at *
  unfold cut
  omega

theorem finite_short {k e c h v z p t : Int}
    (hw : wedge k e c) (hd : dataOK e h v z p t)
    (hp : p ≤ 164*k) : 36*k ≤ saving k e c h v z p t := by
  by_cases hu : saving k e c h v z p t < 36*k
  case neg => omega
  have extra := retained hw hd hu
  unfold dataOK at hd
  omega

theorem same_top {k e c h v z p : Int}
    (hw : wedge k e c) (hd : dataOK e h v z p 0) :
    36*k ≤ saving k e c h v z p 0 := by
  by_cases hu : saving k e c h v z p 0 < 36*k
  case neg => omega
  have extra := retained hw hd hu
  unfold dataOK at hd
  omega

theorem still_zero (k : Int) (hk : 0 < k) :
    wedge k (182*k) (218*k) ∧
    dataOK (182*k) 0 0 0 (182*k) (36*k-1) ∧
    saving k (182*k) (218*k) 0 0 0 (182*k) (36*k-1) = 0 := by
  unfold wedge dataOK saving credit
  omega

theorem benchmark :
    (351 : Nat)^35 < 2^296 ∧ (2 : Nat)^296 < 352^35 ∧
    (359593 : Nat)^34 < 2^296 * 1000^34 := by decide

end AngleBudget
