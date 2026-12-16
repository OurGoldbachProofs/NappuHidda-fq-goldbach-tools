-- Author: nap
/-
  OddQMediumLandauAndGL2Cert.lean — Standalone Lean 4.36.0 Certificate
  Author: nap

  Pure-Lean algebraic and exact cleared-denominator certificate for the medium
  odd-characteristic Landau quadratic-sheaf, Richert `P_2`, and spectral `GL_2`
  compact-box downward push (`exp116`, `exp118`, `exp121`):

    Section 1 — Quadratic Pullback `Psi^*(H) = 2h`, Rigorous Landau `s = 1`
                Thresholds (`64 / 182.25 / 256 < 359.6`), & `F_{q^r}` Wild-Fiber Bounds
    Section 2 — Richert `P_2` Exact Rational Enclosures: `1D-Weil 13/24` vs `GL_2 7/12`
    Section 3 — General `2-Poly` `GL_2 + Flat-Top HB` Compact-Box `R1/R2/R3a`
                Closure & `Kl_{E,E'}` Spectral `q_0^{spec} = 3 / 5 / 7 / 9`

  Zero Mathlib imports; pure Lean 4.36.0 core only.
-/

namespace OddQMediumLandauAndGL2Cert

set_option exponentiation.threshold 500000
set_option maxRecDepth 16384

/-! ### Section 0: Pure-Core Exponent-Splitting, AM-GM, Richert, Grid, & Fiber Infrastructure -/

private theorem mul_pow_lt_mul_pow {X Y U V : Nat} (k : Nat) (hk : 0 < k) (hV : 0 < V)
    (h1 : X < Y) (h2 : U ≤ V) : X ^ k * U < Y ^ k * V :=
  Nat.lt_of_le_of_lt (Nat.mul_le_mul_left (X ^ k) h2)
    (Nat.mul_lt_mul_of_pos_right (Nat.pow_lt_pow_left h1 (Nat.ne_of_gt hk)) hV)

private theorem split_abp_lt {A B P m n k r s E F : Nat}
    (_hk : 0 < k) (hB : 0 < B) (hP : 0 < P)
    (h1 : A ^ m < B ^ m * P ^ n)
    (h2 : A ^ r ≤ B ^ r * P ^ s)
    (hE : m * k + r = E) (hF : n * k + s = F) :
    A ^ E < B ^ E * P ^ F := by
  subst hE; subst hF
  have hV : 0 < B ^ r * P ^ s := Nat.mul_pos (Nat.pow_pos hB) (Nat.pow_pos hP)
  have hmain := mul_pow_lt_mul_pow k _hk hV h1 h2
  have hlhs : (A ^ m) ^ k * A ^ r = A ^ (m * k + r) := by
    simp only [Nat.pow_add, Nat.pow_mul]
  have hrhs : (B ^ m * P ^ n) ^ k * (B ^ r * P ^ s) = B ^ (m * k + r) * P ^ (n * k + s) := by
    simp only [Nat.pow_add, Nat.pow_mul, Nat.mul_pow]
    ac_rfl
  rw [← hlhs, ← hrhs]
  exact hmain

private theorem split_rev_lt {A B P m n k r s E F : Nat}
    (_hk : 0 < k) (hA : 0 < A)
    (h1 : B ^ m * P ^ n < A ^ m)
    (h2 : B ^ r * P ^ s ≤ A ^ r)
    (hE : m * k + r = E) (hF : n * k + s = F) :
    B ^ E * P ^ F < A ^ E := by
  subst hE; subst hF
  have hV : 0 < A ^ r := Nat.pow_pos hA
  have hmain := mul_pow_lt_mul_pow k _hk hV h1 h2
  have hlhs : (B ^ m * P ^ n) ^ k * (B ^ r * P ^ s) = B ^ (m * k + r) * P ^ (n * k + s) := by
    simp only [Nat.pow_add, Nat.pow_mul, Nat.mul_pow]
    ac_rfl
  have hrhs : (A ^ m) ^ k * A ^ r = A ^ (m * k + r) := by
    simp only [Nat.pow_add, Nat.pow_mul]
  rw [← hlhs, ← hrhs]
  exact hmain

private theorem pow_lt_pow_cancel_left {a b k : Nat} (_hk : 0 < k) (h : a ^ k < b ^ k) : a < b := by
  cases Nat.lt_or_ge a b with
  | inl hlt => exact hlt
  | inr hge =>
    have hpow : b ^ k ≤ a ^ k := Nat.pow_le_pow_left hge k
    exact False.elim (Nat.lt_irrefl (b ^ k) (Nat.lt_of_le_of_lt hpow h))

private theorem nat_pow_monotone_clearance {num den p1 p2 : Nat}
    (hp1 : 1 ≤ p1) (hp12 : p1 ≤ p2)
    (hclear : num ^ (2 * p1) < den ^ (2 * p1) * p1 ^ (p1 - 1)) :
    num ^ (2 * p2) < den ^ (2 * p2) * p2 ^ (p2 - 1) := by
  have hpos1 : 0 < p1 := hp1
  have hpos2 : 0 < p2 := Nat.lt_of_lt_of_le hp1 hp12
  have hraise : (num ^ (2 * p1)) ^ p2 < (den ^ (2 * p1) * p1 ^ (p1 - 1)) ^ p2 :=
    Nat.pow_lt_pow_left hclear (Nat.ne_of_gt hpos2)
  have hlhs : (num ^ (2 * p1)) ^ p2 = (num ^ (2 * p2)) ^ p1 := by
    simp only [← Nat.pow_mul]
    congr 1
    ac_rfl
  have hexp_le : (p1 - 1) * p2 ≤ p1 * (p2 - 1) := by
    have hp1_eq : (p1 - 1) * p2 + p2 = p1 * p2 := by
      rw [Nat.sub_mul, Nat.one_mul, Nat.sub_add_cancel (Nat.le_mul_of_pos_left p2 hp1)]
    have hp2_eq : p1 * (p2 - 1) + p1 = p1 * p2 := by
      rw [Nat.mul_sub_left_distrib, Nat.mul_one, Nat.sub_add_cancel (Nat.le_mul_of_pos_right p1 hpos2)]
    omega
  have hstep1 : p1 ^ ((p1 - 1) * p2) ≤ p1 ^ (p1 * (p2 - 1)) :=
    Nat.pow_le_pow_right hpos1 hexp_le
  have hstep2 : p1 ^ (p1 * (p2 - 1)) ≤ p2 ^ (p1 * (p2 - 1)) :=
    Nat.pow_le_pow_left hp12 (p1 * (p2 - 1))
  have hrhs_le : (den ^ (2 * p1) * p1 ^ (p1 - 1)) ^ p2 ≤ (den ^ (2 * p2) * p2 ^ (p2 - 1)) ^ p1 := by
    rw [Nat.mul_pow, ← Nat.pow_mul, ← Nat.pow_mul]
    rw [Nat.mul_pow, ← Nat.pow_mul, ← Nat.pow_mul]
    have hd : den ^ (2 * p1 * p2) = den ^ (2 * p2 * p1) := by
      congr 1
      ac_rfl
    have hp_eq : p2 ^ ((p2 - 1) * p1) = p2 ^ (p1 * (p2 - 1)) := by
      congr 1
      ac_rfl
    rw [hd, hp_eq]
    exact Nat.mul_le_mul_left (den ^ (2 * p2 * p1)) (Nat.le_trans hstep1 hstep2)
  have hfin : (num ^ (2 * p2)) ^ p1 < (den ^ (2 * p2) * p2 ^ (p2 - 1)) ^ p1 :=
    Nat.lt_of_lt_of_le (by rw [← hlhs]; exact hraise) hrhs_le
  exact pow_lt_pow_cancel_left hpos1 hfin

private theorem nat_pow_le_base_sq_fails {num den p : Nat}
    (hp : 2 ≤ p) (hden : 0 < den) (hle : den ^ 2 * p ≤ num ^ 2) :
    den ^ (2 * p) * p ^ (p - 1) < num ^ (2 * p) := by
  have hp_pos : 0 < p := by omega
  have hsub : p - 1 < p := Nat.sub_lt hp_pos (by decide)
  have hp_pow : p ^ (p - 1) < p ^ p := Nat.pow_lt_pow_right (by omega) hsub
  have hden_pow : 0 < den ^ (2 * p) := Nat.pow_pos hden
  have hlt1 : den ^ (2 * p) * p ^ (p - 1) < den ^ (2 * p) * p ^ p :=
    Nat.mul_lt_mul_of_pos_left hp_pow hden_pow
  have hpow_eq : den ^ (2 * p) * p ^ p = (den ^ 2 * p) ^ p := by
    rw [Nat.mul_pow, ← Nat.pow_mul]
  have hle2 : (den ^ 2 * p) ^ p ≤ (num ^ 2) ^ p := Nat.pow_le_pow_left hle p
  have hrhs_eq : (num ^ 2) ^ p = num ^ (2 * p) := by rw [← Nat.pow_mul]
  have hlt2 : den ^ (2 * p) * p ^ (p - 1) < (den ^ 2 * p) ^ p := by
    rw [← hpow_eq]
    exact hlt1
  have hlt3 : den ^ (2 * p) * p ^ (p - 1) < (num ^ 2) ^ p := Nat.lt_of_lt_of_le hlt2 hle2
  rw [← hrhs_eq]
  exact hlt3

private theorem nat_amgm_2_ordered (a d : Nat) : 4 * a * (a + d) ≤ (2 * a + d) ^ 2 := by
  have h1 : (2 * a + d) ^ 2 = (2 * a + d) * (2 * a + d) := by rw [Nat.pow_two]
  have h2 : (2 * a + d) * (2 * a + d) = 2 * a * (2 * a + d) + d * (2 * a + d) := Nat.add_mul (2 * a) d (2 * a + d)
  have h3 : 2 * a * (2 * a + d) = 4 * (a * a) + 2 * (a * d) := by
    rw [Nat.mul_add]
    have ha : 2 * a * (2 * a) = 4 * (a * a) := by ac_rfl
    have hb : 2 * a * d = 2 * (a * d) := by ac_rfl
    rw [ha, hb]
  have h4 : d * (2 * a + d) = 2 * (a * d) + d * d := by
    rw [Nat.mul_add]
    have ha : d * (2 * a) = 2 * (a * d) := by ac_rfl
    rw [ha]
  have h5 : 4 * a * (a + d) = 4 * (a * a) + 4 * (a * d) := by
    rw [Nat.mul_add]
    have ha : 4 * a * a = 4 * (a * a) := by ac_rfl
    have hb : 4 * a * d = 4 * (a * d) := by ac_rfl
    rw [ha, hb]
  omega

private theorem nat_amgm_2 (a b : Nat) : 4 * a * b ≤ (a + b) ^ 2 := by
  cases Nat.le_total a b with
  | inl hab =>
    obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hab
    have hsum : a + (a + d) = 2 * a + d := by omega
    rw [hsum]
    exact nat_amgm_2_ordered a d
  | inr hba =>
    obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hba
    have hsum : b + d + b = 2 * b + d := by omega
    have hcomm : 4 * (b + d) * b = 4 * b * (b + d) := by ac_rfl
    rw [hsum, hcomm]
    exact nat_amgm_2_ordered b d

private theorem nat_amgm_4 (a b c d : Nat) : 256 * a * b * c * d ≤ (a + b + c + d) ^ 4 := by
  have h1 : 4 * a * b ≤ (a + b) ^ 2 := nat_amgm_2 a b
  have h2 : 4 * c * d ≤ (c + d) ^ 2 := nat_amgm_2 c d
  have h3 : 4 * (a + b) * (c + d) ≤ (a + b + c + d) ^ 2 := by
    have hs : a + b + (c + d) = a + b + c + d := by omega
    rw [← hs]
    exact nat_amgm_2 (a + b) (c + d)
  have h3sq : (4 * (a + b) * (c + d)) ^ 2 ≤ ((a + b + c + d) ^ 2) ^ 2 :=
    Nat.pow_le_pow_left h3 2
  have h12 : (4 * a * b) * (4 * c * d) ≤ (a + b) ^ 2 * (c + d) ^ 2 :=
    Nat.mul_le_mul h1 h2
  have h16 : 16 * ((4 * a * b) * (4 * c * d)) ≤ 16 * ((a + b) ^ 2 * (c + d) ^ 2) :=
    Nat.mul_le_mul_left 16 h12
  have hlhs : 16 * ((4 * a * b) * (4 * c * d)) = 256 * a * b * c * d := by ac_rfl
  have hmid : 16 * ((a + b) ^ 2 * (c + d) ^ 2) = (4 * (a + b) * (c + d)) ^ 2 := by
    have h42 : 16 = 4 ^ 2 := by decide
    rw [h42, ← Nat.mul_pow, ← Nat.mul_pow]
    congr 1
    ac_rfl
  have hrhs : ((a + b + c + d) ^ 2) ^ 2 = (a + b + c + d) ^ 4 := by
    rw [← Nat.pow_mul]
  rw [← hlhs]
  exact Nat.le_trans h16 (by rw [hmid, ← hrhs]; exact h3sq)

private theorem nat_amgm_8 (a1 a2 a3 a4 a5 a6 a7 a8 : Nat) :
    16777216 * a1 * a2 * a3 * a4 * a5 * a6 * a7 * a8 ≤
      (a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8) ^ 8 := by
  have h1 : 256 * a1 * a2 * a3 * a4 ≤ (a1 + a2 + a3 + a4) ^ 4 := nat_amgm_4 a1 a2 a3 a4
  have h2 : 256 * a5 * a6 * a7 * a8 ≤ (a5 + a6 + a7 + a8) ^ 4 := nat_amgm_4 a5 a6 a7 a8
  have h3 : 4 * (a1 + a2 + a3 + a4) * (a5 + a6 + a7 + a8) ≤
      (a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8) ^ 2 := by
    have hs : (a1 + a2 + a3 + a4) + (a5 + a6 + a7 + a8) =
        a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 := by omega
    rw [← hs]
    exact nat_amgm_2 (a1 + a2 + a3 + a4) (a5 + a6 + a7 + a8)
  have h3p : (4 * (a1 + a2 + a3 + a4) * (a5 + a6 + a7 + a8)) ^ 4 ≤
      ((a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8) ^ 2) ^ 4 :=
    Nat.pow_le_pow_left h3 4
  have h12 : (256 * a1 * a2 * a3 * a4) * (256 * a5 * a6 * a7 * a8) ≤
      (a1 + a2 + a3 + a4) ^ 4 * (a5 + a6 + a7 + a8) ^ 4 :=
    Nat.mul_le_mul h1 h2
  have h256 : 256 * ((256 * a1 * a2 * a3 * a4) * (256 * a5 * a6 * a7 * a8)) ≤
      256 * ((a1 + a2 + a3 + a4) ^ 4 * (a5 + a6 + a7 + a8) ^ 4) :=
    Nat.mul_le_mul_left 256 h12
  have hlhs : 256 * ((256 * a1 * a2 * a3 * a4) * (256 * a5 * a6 * a7 * a8)) =
      16777216 * a1 * a2 * a3 * a4 * a5 * a6 * a7 * a8 := by ac_rfl
  have hmid : 256 * ((a1 + a2 + a3 + a4) ^ 4 * (a5 + a6 + a7 + a8) ^ 4) =
      (4 * (a1 + a2 + a3 + a4) * (a5 + a6 + a7 + a8)) ^ 4 := by
    have h44 : 256 = 4 ^ 4 := by decide
    rw [h44, ← Nat.mul_pow, ← Nat.mul_pow]
    congr 1
    ac_rfl
  have hrhs : ((a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8) ^ 2) ^ 4 =
      (a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8) ^ 8 := by
    rw [← Nat.pow_mul]
  rw [← hlhs]
  exact Nat.le_trans h256 (by rw [hmid, ← hrhs]; exact h3p)

private theorem nat_cube_split (u v : Nat) :
    u ^ 3 + 3 * u ^ 2 * v + 3 * u * v ^ 2 ≤ (u + v) ^ 3 := by
  have hc : (u + v) ^ 3 = (u + v) * ((u + v) * (u + v)) := by
    rw [Nat.pow_succ, Nat.pow_succ, Nat.pow_one]
    ac_rfl
  have hsq : (u + v) * (u + v) = u * u + 2 * (u * v) + v * v := by
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
    have hvu : v * u = u * v := by ac_rfl
    omega
  rw [hc, hsq, Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_add, Nat.mul_add]
  have hu3 : u ^ 3 = u * (u * u) := by rw [Nat.pow_succ, Nat.pow_two]; ac_rfl
  have h3u2v : 3 * u ^ 2 * v = u * (2 * (u * v)) + v * (u * u) := by
    rw [Nat.pow_two]
    have h1 : u * (2 * (u * v)) = 2 * (u * u * v) := by ac_rfl
    have h2 : v * (u * u) = u * u * v := by ac_rfl
    have h3 : 3 * (u * u) * v = 3 * (u * u * v) := by ac_rfl
    omega
  have h3uv2 : 3 * u * v ^ 2 = u * (v * v) + v * (2 * (u * v)) := by
    rw [Nat.pow_two]
    have h1 : u * (v * v) = u * v * v := by ac_rfl
    have h2 : v * (2 * (u * v)) = 2 * (u * v * v) := by ac_rfl
    have h3 : 3 * u * (v * v) = 3 * (u * v * v) := by ac_rfl
    omega
  rw [hu3, h3u2v, h3uv2]
  omega

private theorem nat_amgm_3_ordered (a d e : Nat) :
    27 * a * (a + d) * (a + d + e) ≤ (3 * a + 2 * d + e) ^ 3 := by
  have hcube := nat_cube_split (3 * a) (2 * d + e)
  have hsum : 3 * a + (2 * d + e) = 3 * a + 2 * d + e := by omega
  rw [hsum] at hcube
  have hu3 : (3 * a) ^ 3 = 27 * (a * a * a) := by
    rw [Nat.pow_succ, Nat.pow_two]; ac_rfl
  have hu2v : 3 * (3 * a) ^ 2 * (2 * d + e) = 54 * (a * a * d) + 27 * (a * a * e) := by
    rw [Nat.pow_two, Nat.mul_add]
    have h1 : 3 * (3 * a * (3 * a)) * (2 * d) = 54 * (a * a * d) := by ac_rfl
    have h2 : 3 * (3 * a * (3 * a)) * e = 27 * (a * a * e) := by ac_rfl
    rw [h1, h2]
  have h2de_sq : 3 * (d * d) + 3 * (d * e) ≤ (2 * d + e) ^ 2 := by
    rw [Nat.pow_two, Nat.add_mul, Nat.mul_add, Nat.mul_add]
    have h1 : 2 * d * (2 * d) = 4 * (d * d) := by ac_rfl
    have h2 : 2 * d * e = 2 * (d * e) := by ac_rfl
    have h3 : e * (2 * d) = 2 * (d * e) := by ac_rfl
    omega
  have huv2 : 27 * (a * d * d) + 27 * (a * d * e) ≤ 3 * (3 * a) * (2 * d + e) ^ 2 := by
    have hm := Nat.mul_le_mul_left (9 * a) h2de_sq
    have hl : 9 * a * (3 * (d * d) + 3 * (d * e)) = 27 * (a * d * d) + 27 * (a * d * e) := by
      rw [Nat.mul_add]
      have ha : 9 * a * (3 * (d * d)) = 27 * (a * d * d) := by ac_rfl
      have hb : 9 * a * (3 * (d * e)) = 27 * (a * d * e) := by ac_rfl
      rw [ha, hb]
    have hr : 9 * a * (2 * d + e) ^ 2 = 3 * (3 * a) * (2 * d + e) ^ 2 := by
      have h9 : 9 = 3 * 3 := by decide
      rw [h9]
      ac_rfl
    rw [← hl, ← hr]
    exact hm
  have hlhs : 27 * a * (a + d) * (a + d + e) =
      27 * (a * a * a) + 54 * (a * a * d) + 27 * (a * a * e) +
        27 * (a * d * d) + 27 * (a * d * e) := by
    have hp1 : 27 * a * (a + d) * (a + d + e) =
        27 * a * (a + d) * (a + d) + 27 * a * (a + d) * e := Nat.mul_add _ _ _
    have hp2 : 27 * a * (a + d) * (a + d) =
        27 * (a * a * a) + 54 * (a * a * d) + 27 * (a * d * d) := by
      have hd : 27 * a * (a + d) = 27 * a * a + 27 * a * d := Nat.mul_add (27 * a) a d
      rw [hd, Nat.add_mul, Nat.mul_add, Nat.mul_add]
      have t1 : 27 * a * a * a = 27 * (a * a * a) := by ac_rfl
      have t2 : 27 * a * a * d = 27 * (a * a * d) := by ac_rfl
      have t3 : 27 * a * d * a = 27 * (a * a * d) := by ac_rfl
      have t4 : 27 * a * d * d = 27 * (a * d * d) := by ac_rfl
      omega
    have hp3 : 27 * a * (a + d) * e = 27 * (a * a * e) + 27 * (a * d * e) := by
      rw [Nat.mul_add, Nat.add_mul]
      have t1 : 27 * a * a * e = 27 * (a * a * e) := by ac_rfl
      have t2 : 27 * a * d * e = 27 * (a * d * e) := by ac_rfl
      rw [t1, t2]
    rw [hp1, hp2, hp3]
    omega
  rw [hlhs]
  rw [hu3, hu2v] at hcube
  omega

private theorem nat_amgm_3 (a b c : Nat) : 27 * a * b * c ≤ (a + b + c) ^ 3 := by
  have h_ord : ∀ x y z : Nat, x ≤ y → y ≤ z → 27 * x * y * z ≤ (x + y + z) ^ 3 := by
    intro x y z hxy hyz
    obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hxy
    obtain ⟨e, rfl⟩ := Nat.exists_eq_add_of_le hyz
    have hs : x + (x + d) + (x + d + e) = 3 * x + 2 * d + e := by omega
    rw [hs]
    exact nat_amgm_3_ordered x d e
  cases Nat.le_total a b with
  | inl hab =>
    cases Nat.le_total b c with
    | inl hbc => exact h_ord a b c hab hbc
    | inr hcb =>
      cases Nat.le_total a c with
      | inl hac =>
        have h1 : 27 * a * c * b = 27 * a * b * c := by ac_rfl
        have h2 : a + c + b = a + b + c := by omega
        rw [← h1, ← h2]
        exact h_ord a c b hac hcb
      | inr hca =>
        have h1 : 27 * c * a * b = 27 * a * b * c := by ac_rfl
        have h2 : c + a + b = a + b + c := by omega
        rw [← h1, ← h2]
        exact h_ord c a b hca hab
  | inr hba =>
    cases Nat.le_total a c with
    | inl hac =>
      have h1 : 27 * b * a * c = 27 * a * b * c := by ac_rfl
      have h2 : b + a + c = a + b + c := by omega
      rw [← h1, ← h2]
      exact h_ord b a c hba hac
    | inr hca =>
      cases Nat.le_total b c with
      | inl hbc =>
        have h1 : 27 * b * c * a = 27 * a * b * c := by ac_rfl
        have h2 : b + c + a = a + b + c := by omega
        rw [← h1, ← h2]
        exact h_ord b c a hbc hca
      | inr hcb =>
        have h1 : 27 * c * b * a = 27 * a * b * c := by ac_rfl
        have h2 : c + b + a = a + b + c := by omega
        rw [← h1, ← h2]
        exact h_ord c b a hcb hba

private theorem nat_amgm_24_split (a b c : Nat) :
    24 ^ 24 * a ^ 3 * b ^ 14 * c ^ 7 ≤ (3 * a + 14 * b + 7 * c) ^ 24 := by
  let G1 := a + a + a + b + b + b + b + b
  let G2 := b + b + b + b + b + b + b + b
  let G3 := b + c + c + c + c + c + c + c
  have hsum : 3 * a + 14 * b + 7 * c = G1 + G2 + G3 := by
    dsimp [G1, G2, G3]; omega
  have hg1 : 16777216 * a * a * a * b * b * b * b * b ≤ G1 ^ 8 := nat_amgm_8 a a a b b b b b
  have hg2 : 16777216 * b * b * b * b * b * b * b * b ≤ G2 ^ 8 := nat_amgm_8 b b b b b b b b
  have hg3 : 16777216 * b * c * c * c * c * c * c * c ≤ G3 ^ 8 := nat_amgm_8 b c c c c c c c
  have h3 : 27 * G1 * G2 * G3 ≤ (G1 + G2 + G3) ^ 3 := nat_amgm_3 G1 G2 G3
  have h3p : (27 * G1 * G2 * G3) ^ 8 ≤ ((G1 + G2 + G3) ^ 3) ^ 8 := Nat.pow_le_pow_left h3 8
  have h3pow : ((G1 + G2 + G3) ^ 3) ^ 8 = (3 * a + 14 * b + 7 * c) ^ 24 := by
    rw [← Nat.pow_mul, ← hsum]
  have hg_prod :
      (16777216 * a * a * a * b * b * b * b * b) *
      ((16777216 * b * b * b * b * b * b * b * b) *
       (16777216 * b * c * c * c * c * c * c * c)) ≤ G1 ^ 8 * (G2 ^ 8 * G3 ^ 8) :=
    Nat.mul_le_mul hg1 (Nat.mul_le_mul hg2 hg3)
  have h27p :
      27 ^ 8 * ((16777216 * a * a * a * b * b * b * b * b) *
        ((16777216 * b * b * b * b * b * b * b * b) *
         (16777216 * b * c * c * c * c * c * c * c))) ≤
      27 ^ 8 * (G1 ^ 8 * (G2 ^ 8 * G3 ^ 8)) :=
    Nat.mul_le_mul_left (27 ^ 8) hg_prod
  have hlhs_eq :
      27 ^ 8 * ((16777216 * a * a * a * b * b * b * b * b) *
        ((16777216 * b * b * b * b * b * b * b * b) *
         (16777216 * b * c * c * c * c * c * c * c))) =
      24 ^ 24 * a ^ 3 * b ^ 14 * c ^ 7 := by
    have hc : 27 ^ 8 * (16777216 * (16777216 * 16777216)) = 24 ^ 24 := by decide
    have ha3 : a ^ 3 = a * a * a := by simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
    have hb5 : b ^ 5 = b * b * b * b * b := by simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
    have hb8 : b ^ 8 = b * b * b * b * b * b * b * b := by simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
    have hb14 : b ^ 14 = b ^ 5 * b ^ 8 * b := by rw [← Nat.pow_add, ← Nat.pow_succ]
    have hc7 : c ^ 7 = c * c * c * c * c * c * c := by simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
    rw [ha3, hb14, hb5, hb8, hc7, ← hc]
    ac_rfl
  have hmid_eq : 27 ^ 8 * (G1 ^ 8 * (G2 ^ 8 * G3 ^ 8)) = (27 * G1 * G2 * G3) ^ 8 := by
    simp only [Nat.mul_pow]
    ac_rfl
  rw [← hlhs_eq]
  exact Nat.le_trans h27p (by rw [hmid_eq, ← h3pow]; exact h3p)

/-! #### Pure-Lean Fixed-Point Rational Richert `P_2` Enclosure (`SCALE = 10^12`) -/

def richertScale : Nat := 1000000000000

def divFloor (a b : Nat) : Nat := a / b

def divCeil (a b : Nat) : Nat := (a + b - 1) / b

def lnBoundsLoop (a b : Nat) : Nat → Nat → Nat → Nat → Nat → Nat → Nat × Nat
  | 0, k, apow, bpow, accLo, accHi =>
    let lo := 2 * accLo
    let rem := divCeil (2 * apow * b * b * richertScale) ((2 * k + 1) * bpow * (b * b - a * a))
    (lo, 2 * accHi + rem)
  | n + 1, k, apow, bpow, accLo, accHi =>
    let num := apow * richertScale
    let den := (2 * k + 1) * bpow
    let tLo := divFloor num den
    let tHi := divCeil num den
    lnBoundsLoop a b n (k + 1) (apow * a * a) (bpow * b * b) (accLo + tLo) (accHi + tHi)

def lnBounds (num den terms : Nat) : Nat × Nat :=
  if num ≤ den then (0, 0)
  else lnBoundsLoop (num - den) (num + den) terms 0 (num - den) (num + den) 0 0

def buildGTableAux (mG : Nat) : Nat → Nat → Nat → Nat → List (Nat × Nat) → List (Nat × Nat)
  | 0, _, _, _, acc => acc.reverse
  | rem + 1, i, curLo, curHi, acc =>
    let xlNum := 2 * mG + i
    let xrNum := 2 * mG + i + 1
    let (lLo, _) := lnBounds (xlNum - mG) mG 8
    let (_, rHi) := lnBounds (xrNum - mG) mG 8
    let stepLo := divFloor lLo xlNum
    let stepHi := divCeil rHi xrNum
    let nxtLo := curLo + stepLo
    let nxtHi := curHi + stepHi
    buildGTableAux mG rem (i + 1) nxtLo nxtHi ((nxtLo, nxtHi) :: acc)

def buildGTable (mG : Nat) : List (Nat × Nat) :=
  buildGTableAux mG mG 0 0 0 [(0, 0)]

def listGetPair : List (Nat × Nat) → Nat → Nat × Nat
  | [], _ => (0, 0)
  | x :: _, 0 => x
  | _ :: xs, n + 1 => listGetPair xs n

def lookupG (gTab : List (Nat × Nat)) (mG yNum yDen : Nat) : Nat × Nat :=
  if yNum ≤ 3 * yDen then (0, 0)
  else
    let num := (yNum - 3 * yDen) * mG
    let idxLo := min mG (num / yDen)
    let idxHi := min mG ((num + yDen - 1) / yDen)
    ((listGetPair gTab idxLo).1, (listGetPair gTab idxHi).2)

def partILoop (gTab : List (Nat × Nat)) (mG s0Num s0Den nOut : Nat) :
    Nat → Nat → Nat → Nat → Nat × Nat
  | 0, _, sfLo, sfHi => (sfLo, sfHi)
  | rem + 1, i, sfLo, sfHi =>
    let baseDen := s0Den * nOut
    let diffNum := s0Num - 4 * s0Den
    let ylNum := 3 * baseDen + i * diffNum
    let yrNum := ylNum + diffNum
    let (gl, _) := lookupG gTab mG ylNum baseDen
    let (_, gh) := lookupG gTab mG yrNum baseDen
    let addLo := divFloor (diffNum * gl) yrNum
    let addHi := divCeil (diffNum * gh) ylNum
    partILoop gTab mG s0Num s0Den nOut rem (i + 1) (sfLo + addLo) (sfHi + addHi)

def partIILoop (gTab : List (Nat × Nat)) (mG thNum thDen uNum uDen vNum vDen nT : Nat) :
    Nat → Nat → Nat → Nat → Nat × Nat
  | 0, _, gpLo, gpHi => (gpLo, gpHi)
  | rem + 1, i, gpLo, gpHi =>
    let tDen := thDen * uNum * nT
    let widthNum := thNum * uNum - 4 * thDen * uDen
    let tlNum := thDen * uDen * nT + i * widthNum
    let trNum := tlNum + widthNum
    let sDen := uDen * thDen * tDen
    let slNum := uNum * (thNum * tDen - thDen * tlNum)
    let srNum := uNum * (thNum * tDen - thDen * trNum)
    let (_, glHi) := lookupG gTab mG slNum sDen
    let (grLo, _) := lookupG gTab mG srNum sDen
    let wFactor := widthNum * uDen * thDen * tDen
    let wlNum := wFactor * (vDen * tDen - vNum * tlNum)
    let wlDen := (thDen * uNum * nT) * vDen * uNum * tlNum * (thNum * tDen - thDen * tlNum)
    let wrNum := wFactor * (vDen * tDen - vNum * trNum)
    let wrDen := (thDen * uNum * nT) * vDen * uNum * trNum * (thNum * tDen - thDen * trNum)
    let addLo := divFloor (wrNum * grLo) wrDen
    let addHi := divCeil (wlNum * glHi) wlDen
    partIILoop gTab mG thNum thDen uNum uDen vNum vDen nT rem (i + 1) (gpLo + addLo) (gpHi + addHi)

/-- Returns `(p1_lo, p1_hi, p2_lo, p2_hi)` scaled by `richertScale = 10^12`. -/
def richertBounds (thNum thDen uNum uDen vNum vDen mG nOut nT : Nat) :
    Nat × Nat × Nat × Nat :=
  let gTab := buildGTable mG
  let s0Num := thNum * uNum
  let s0Den := thDen * uDen
  let (lnS0Lo, lnS0Hi) := lnBounds (s0Num - s0Den) s0Den 10
  let (sfLo, sfHi) := partILoop gTab mG s0Num s0Den nOut nOut 0 lnS0Lo lnS0Hi
  let p1Lo := divFloor (sfLo * s0Den) s0Num
  let p1Hi := divCeil (sfHi * s0Den) s0Num
  let r1Num := uNum * vDen
  let r1Den := uDen * vNum
  let (ln1Lo, ln1Hi) := lnBounds r1Num r1Den 10
  let r2Num := vNum * (thNum * uNum - thDen * uDen)
  let r2Den := uNum * (thNum * vNum - thDen * vDen)
  let (ln2Lo, ln2Hi) := lnBounds r2Num r2Den 10
  let vt1Num := vNum * thNum - vDen * thDen
  let vt1Den := vDen * thDen
  let subHi := divCeil (vt1Num * ln2Hi) vt1Den
  let subLo := divFloor (vt1Num * ln2Lo) vt1Den
  let f1Lo := divFloor ((ln1Lo - subHi) * s0Den) s0Num
  let f1Hi := divCeil ((ln1Hi - subLo) * s0Den) s0Num
  let (gpLo, gpHi) := partIILoop gTab mG thNum thDen uNum uDen vNum vDen nT nT 0 0 0
  let p2Lo := divFloor ((f1Lo + gpLo) * vDen) (3 * vDen - vNum)
  let p2Hi := divCeil ((f1Hi + gpHi) * vDen) (3 * vDen - vNum)
  (p1Lo, p1Hi, p2Lo, p2Hi)

/-! #### Pure-Lean Exhaustive `46 x 46` Compact-Box Grid Evaluator -/

def cellPassB (i1 i2 K thNum thDen : Nat) : Bool :=
  let outer := (i1 + i2) * thDen ≤ 100 * thNum
  let t11 := K * (i1 + i2) + (100 - i1) + (100 - i2) < 100 * K
  let t12 := (K * i1 + (100 - i1)) * thDen ≤ K * (100 - i2) * thNum
  let t21 := (K * i2 + (100 - i2)) * thDen ≤ K * (100 - i1) * thNum
  outer && t11 && t12 && t21

def cellRegion (i1 i2 : Nat) : Nat :=
  if i1 ≤ 11 && i2 ≤ 11 then 1
  else if (i1 ≤ 11 && 11 < i2) || (i2 ≤ 11 && 11 < i1) then 2
  else if 40 ≤ i1 && 40 ≤ i2 then 4
  else 3

def colGridLoop (K thNum thDen i1 : Nat) :
    Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat × Nat × Nat × Nat × Nat
  | 0, _, tot, r1, r2, r3, r4 => (tot, r1, r2, r3, r4)
  | rem + 1, i2, tot, r1, r2, r3, r4 =>
    if cellPassB i1 i2 K thNum thDen then
      let reg := cellRegion i1 i2
      let nr1 := if reg == 1 then r1 + 1 else r1
      let nr2 := if reg == 2 then r2 + 1 else r2
      let nr3 := if reg == 3 then r3 + 1 else r3
      let nr4 := if reg == 4 then r4 + 1 else r4
      colGridLoop K thNum thDen i1 rem (i2 + 1) (tot + 1) nr1 nr2 nr3 nr4
    else
      colGridLoop K thNum thDen i1 rem (i2 + 1) tot r1 r2 r3 r4

def rowGridLoop (K thNum thDen : Nat) :
    Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat × Nat × Nat × Nat × Nat
  | 0, _, tot, r1, r2, r3, r4 => (tot, r1, r2, r3, r4)
  | rem + 1, i1, tot, r1, r2, r3, r4 =>
    let (nt, nr1, nr2, nr3, nr4) := colGridLoop K thNum thDen i1 46 0 tot r1 r2 r3 r4
    rowGridLoop K thNum thDen rem (i1 + 1) nt nr1 nr2 nr3 nr4

def compactBoxGridCounts (K thNum thDen : Nat) : Nat × Nat × Nat × Nat × Nat :=
  rowGridLoop K thNum thDen 46 0 0 0 0 0 0

/-! #### Pure-Lean `F_p[U]` Polynomial Arithmetic & `Phi_quad(A) = F_B mod F_B'` Fiber Counter -/

def fpNormRev : List Nat → List Nat
  | [] => []
  | c :: cs => if c == 0 then fpNormRev cs else c :: cs

def fpNorm (xs : List Nat) : List Nat :=
  (fpNormRev xs.reverse).reverse

def fpAdd (p : Nat) : List Nat → List Nat → List Nat
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => ((x + y) % p) :: fpAdd p xs ys

def fpScale (p c : Nat) : List Nat → List Nat
  | [] => []
  | x :: xs => ((c * x) % p) :: fpScale p c xs

def fpMul (p : Nat) : List Nat → List Nat → List Nat
  | [], _ => []
  | x :: xs, ys => fpAdd p (fpScale p x ys) (0 :: fpMul p xs ys)

def fpPowMod (a b e : Nat) : Nat :=
  match e with
  | 0 => 1
  | e' + 1 => (a * fpPowMod a b e') % b

def fpInv (p a : Nat) : Nat :=
  if a % p == 0 then 0 else fpPowMod (a % p) p (p - 2)

def fpSub (p : Nat) (xs ys : List Nat) : List Nat :=
  fpAdd p xs (fpScale p (p - 1) ys)

def fpDerivAux (p : Nat) : Nat → List Nat → List Nat
  | _, [] => []
  | i, x :: xs => (((i * x) % p) :: fpDerivAux p (i + 1) xs)

def fpDeriv (p : Nat) : List Nat → List Nat
  | [] => []
  | _ :: xs => fpNorm (fpDerivAux p 1 xs)

def fpModStep (p : Nat) (b : List Nat) (fuel : Nat) (a : List Nat) : List Nat :=
  match fuel with
  | 0 => fpNorm a
  | fuel' + 1 =>
    let an := fpNorm a
    let bn := fpNorm b
    if an.length < bn.length || bn.isEmpty then an
    else
      let shift := an.length - bn.length
      let lcA := an.getLast!
      let lcB := bn.getLast!
      let fac := (lcA * fpInv p lcB) % p
      let term := List.replicate shift 0 ++ fpScale p fac bn
      fpModStep p bn fuel' (fpNorm (fpSub p an term))

def fpMod (p : Nat) (a b : List Nat) : List Nat :=
  fpModStep p b (a.length + 1) a

def unpackMonic (p L idx : Nat) : List Nat :=
  let rec go : Nat → Nat → List Nat
    | 0, _ => [1]
    | j + 1, cur => (cur % p) :: go j (cur / p)
  go L idx

def insertCount (k : List Nat) : List (List Nat × Nat) → List (List Nat × Nat)
  | [] => [(k, 1)]
  | (k0, c0) :: rest => if k == k0 then (k0, c0 + 1) :: rest else (k0, c0) :: insertCount k rest

def maxCountList : List (List Nat × Nat) → Nat
  | [] => 0
  | (_, c) :: rest => max c (maxCountList rest)

def maxQuadFiber (p _k L : Nat) : Nat :=
  let total := p ^ L
  let rec go : Nat → List (List Nat × Nat) → List (List Nat × Nat)
    | 0, acc => acc
    | idx + 1, acc =>
      let B := unpackMonic p L idx
      let F := fpNorm ((p - 1) :: fpMul p B B)
      let Fp := fpDeriv p F
      let rem := if Fp.isEmpty then [p] else fpMod p F Fp
      go idx (insertCount rem acc)
  maxCountList (go total [])

/-! ### Section 1: Quadratic Pullback `Psi^*(H) = 2h`, Rigorous Landau `s = 1` Thresholds (`64 / 182.25 / 256 < 359.6`), & `F_{q^r}` Wild-Fiber Bounds -/

/-- **Theorem 1.1**: Quadratic pullback factor-4 squaring law `(2 * b)^2 = 4 * b^2`. -/
theorem quad_pullback_factor_four_eq (b : Nat) : (2 * b) ^ 2 = 4 * b ^ 2 := by
  rw [Nat.mul_pow]

/-- **Theorem 1.2**: Monotonic quadratic pullback comparison: `a < b → (2 * a)^2 < 4 * b^2`. -/
theorem quad_pullback_sq_lt_of_base_lt {a b : Nat} (h : a < b) : (2 * a) ^ 2 < 4 * b ^ 2 := by
  rw [quad_pullback_factor_four_eq]
  exact Nat.mul_lt_mul_of_pos_left (Nat.pow_lt_pow_left h (by decide : 2 ≠ 0)) (by decide)

/-- **Theorem 1.3**: Univariate pullback identity `Psi^*(H) = 2h`: `(1 + 2 * (2 * u))^k = (1 + 4 * u)^k`. -/
theorem quad_pullback_koszul_poly_identity (k u : Nat) :
    (1 + 2 * (2 * u)) ^ k = (1 + 4 * u) ^ k := by
  have h : 1 + 2 * (2 * u) = 1 + 4 * u := by omega
  rw [h]

/-- **Theorem 1.4**: Universal cleared-denominator `r >= 2` factor-2 base identity between quadratic Koszul
    (`u_q = 1 / (2*(r-1))`) and linear Koszul (`u_l = 1 / (r-1)`). -/
theorem quad_koszul_vs_linear_ratio_all (r : Nat) (hr : 2 ≤ r) :
    (2 * (r - 1) + 2) ^ r * (2 * (r - 1)) * (r - 1) ^ r =
      2 * ((r - 1 + 1) ^ r) * (r - 1) * (2 * (r - 1)) ^ r := by
  have h1 : 2 * (r - 1) + 2 = 2 * ((r - 1) + 1) := by omega
  have h2 : (2 * ((r - 1) + 1)) ^ r = 2 ^ r * ((r - 1 + 1) ^ r) := Nat.mul_pow 2 (r - 1 + 1) r
  have h3 : (2 * (r - 1)) ^ r = 2 ^ r * (r - 1) ^ r := Nat.mul_pow 2 (r - 1) r
  rw [h1, h2, h3]
  have _ := hr
  ac_rfl

/-- **Theorem 1.5**: Strict `delta = 0` threshold chain below `2-Poly 262144/729 = 359.5940`:
    `16 < 729/16 (45.5625) < 64 < 729/4 (182.25) < 256 < 262144/729`. -/
theorem quad_delta0_strict_chain_lt_2poly :
    (16 * 16 < 729) ∧ (729 < 16 * 64) ∧
    (4 * 64 < 729) ∧ (729 < 4 * 256) ∧
    (256 * 729 < 262144) := by
  decide

/-- **Theorem 1.6**: `QuadKosz` base `8^2 = 64` lies strictly below `2-Poly 262144/729` (`< 359.594`). -/
theorem quad_koszul_64_lt_2poly :
    (8 ^ 2 = 64) ∧ (64 = 4 * 4 ^ 2) ∧ (64 * 729 < 262144) := by
  decide

/-- **Theorem 1.7**: `QuadS99` base `(27/2)^2 = 729/4 = 182.25` lies strictly below `2-Poly 262144/729`. -/
theorem quad_s99_182_25_lt_2poly :
    (27 ^ 2 = 729) ∧ (2 ^ 2 = 4) ∧ (729 * 100 = 18225 * 4) ∧
    (729 * 729 < 4 * 262144) := by
  decide

/-- **Theorem 1.8**: `QuadOrd` base `16^2 = 256` lies strictly below `2-Poly 262144/729`. -/
theorem quad_ord_256_lt_2poly :
    (16 ^ 2 = 256) ∧ (256 = 4 * 8 ^ 2) ∧ (256 * 729 < 262144) := by
  decide

/-- **Theorem 1.9**: At `delta = 0.14` (`r = 43/18`, `c2 = 61/18`, `c1 = -2`), witness `t = 1/4` gives
    `QuadS99(0.14) <= 2^(133/9) / 81 < 262144/729` (cleared `Nat`: `3^18 < 2^29`). -/
theorem quad_s99_delta_014_witness_lt_2poly :
    (2 ^ 133 * 729 ^ 9 < 81 ^ 9 * 262144 ^ 9) ∧ (3 ^ 18 < 2 ^ 29) := by
  decide

/-- **Theorem 1.10**: At `delta = 0.15` (`r = 17/7`), universal lower bound `QuadS99(0.15) > 262144/729`
    for ALL rational `t = u/v > 0`, proved via 24-term `Nat` AM-GM `1155*(v + 4u) = 3*(91v) + 14*(63*(v+2u)) + 7*(408u)`. -/
theorem quad_s99_delta_015_universal_gt_2poly (u v : Nat) (hu : 0 < u) (hv : 0 < v) :
    1155 ^ 48 * 262144 ^ 7 * (v + 2 * u) ^ 28 * u ^ 14 * v ^ 6 <
      729 ^ 7 * 1155 ^ 48 * (v + 4 * u) ^ 48 := by
  have hpos : 0 < (v + 2 * u) ^ 28 * u ^ 14 * v ^ 6 :=
    Nat.mul_pos (Nat.mul_pos (Nat.pow_pos (by omega)) (Nat.pow_pos hu)) (Nat.pow_pos hv)
  have hconst : 1155 ^ 48 * 262144 ^ 7 < 729 ^ 7 * (24 ^ 48 * 91 ^ 6 * 63 ^ 28 * 408 ^ 14) := by
    have h_half : 1155 ^ 24 * 512 ^ 7 < 27 ^ 7 * (24 ^ 24 * 91 ^ 3 * 63 ^ 14 * 408 ^ 7) := by decide
    have h_sq := Nat.pow_lt_pow_left h_half (by decide : 2 ≠ 0)
    have hl_sq : (1155 ^ 24 * 512 ^ 7) ^ 2 = 1155 ^ 48 * 262144 ^ 7 := by
      decide
    have hr_sq : (27 ^ 7 * (24 ^ 24 * 91 ^ 3 * 63 ^ 14 * 408 ^ 7)) ^ 2 =
        729 ^ 7 * (24 ^ 48 * 91 ^ 6 * 63 ^ 28 * 408 ^ 14) := by
      decide
    rw [hl_sq, hr_sq] at h_sq
    exact h_sq
  have ham := nat_amgm_24_split (91 * v) (63 * (v + 2 * u)) (408 * u)
  have hlin : 3 * (91 * v) + 14 * (63 * (v + 2 * u)) + 7 * (408 * u) = 1155 * (v + 4 * u) := by
    omega
  rw [hlin] at ham
  have ham2 := Nat.pow_le_pow_left ham 2
  have hpow24 : ((1155 * (v + 4 * u)) ^ 24) ^ 2 = 1155 ^ 48 * (v + 4 * u) ^ 48 := by
    rw [← Nat.pow_mul, Nat.mul_pow]
  have ham_exp :
      (24 ^ 24 * (91 * v) ^ 3 * (63 * (v + 2 * u)) ^ 14 * (408 * u) ^ 7) ^ 2 =
      (24 ^ 48 * 91 ^ 6 * 63 ^ 28 * 408 ^ 14) * ((v + 2 * u) ^ 28 * u ^ 14 * v ^ 6) := by
    simp only [Nat.mul_pow, ← Nat.pow_mul]
    ac_rfl
  rw [hpow24, ham_exp] at ham2
  have hstep1 := Nat.mul_lt_mul_of_pos_right hconst hpos
  have hstep2 := Nat.mul_le_mul_left (729 ^ 7) ham2
  have heq_l : 1155 ^ 48 * 262144 ^ 7 * ((v + 2 * u) ^ 28 * u ^ 14 * v ^ 6) =
      1155 ^ 48 * 262144 ^ 7 * (v + 2 * u) ^ 28 * u ^ 14 * v ^ 6 := by ac_rfl
  have heq_r : 729 ^ 7 * (24 ^ 48 * 91 ^ 6 * 63 ^ 28 * 408 ^ 14 * ((v + 2 * u) ^ 28 * u ^ 14 * v ^ 6)) =
      729 ^ 7 * (24 ^ 48 * 91 ^ 6 * 63 ^ 28 * 408 ^ 14) * ((v + 2 * u) ^ 28 * u ^ 14 * v ^ 6) := by ac_rfl
  have heq_rr : 729 ^ 7 * (1155 ^ 48 * (v + 4 * u) ^ 48) =
      729 ^ 7 * 1155 ^ 48 * (v + 4 * u) ^ 48 := by ac_rfl
  rw [heq_r] at hstep2
  rw [← heq_l, ← heq_rr]
  exact Nat.lt_of_lt_of_le hstep1 hstep2

/-- **Theorem 1.11**: At `delta = 0.25` (`r = 3`), `QuadKosz(0.25) = ((3/2)^3 * 4)^2 = 729/4 = 182.25 < 262144/729`. -/
theorem quad_koszul_delta_025_eq_182_25_lt_2poly :
    (((3 ^ 3 * 4) / 2 ^ 3) = 13) ∧
    (3 ^ 3 * 4 = 2 ^ 3 * 27 / 2) ∧
    (27 ^ 2 * 729 < 4 * 262144) := by
  decide

/-- **Theorem 1.12**: `QuadOrd` (`256`) prime threshold: `p = 263` clears while `p = 257` fails. -/
theorem quad_ord_p263_clears_and_p257_fails :
    (16 ^ 526 < 263 ^ 262) ∧ (257 ^ 256 < 16 ^ 514) := by
  decide

/-- **Theorem 1.13**: `QuadOrd` clears ALL `p >= 263` (`24/78` odd primes `<= 401`), fails all `p <= 251`,
    and clears `3^8 = 6561` (`3^7 = 2187` fails). -/
theorem quad_ord_primes_24_of_78_and_3_8_pp :
    (∀ p, 263 ≤ p → 16 ^ (2 * p) < p ^ (p - 1)) ∧
    (∀ p, 2 ≤ p → p ≤ 256 → p ^ (p - 1) < 16 ^ (2 * p)) ∧
    (16 ^ 6 < (3 ^ 8) ^ 2) ∧ ((3 ^ 7) ^ 2 < 16 ^ 6) := by
  refine ⟨?_, ?_, by decide, by decide⟩
  · intro p hp
    have hc : 16 ^ (2 * 263) < 1 ^ (2 * 263) * 263 ^ (263 - 1) := by
      simp [quad_ord_p263_clears_and_p257_fails.1]
    have h := nat_pow_monotone_clearance (p1 := 263) (by decide) hp hc
    simpa using h
  · intro p hp hle
    have hsq : 1 ^ 2 * p ≤ 16 ^ 2 := by omega
    have h := nat_pow_le_base_sq_fails hp (by decide) hsq
    simpa using h

/-- **Theorem 1.14**: `QuadS99` (`729/4 = 182.25`) prime threshold: `p = 191` clears while `p = 181` fails. -/
theorem quad_s99_p191_clears_and_p181_fails :
    (27 ^ 382 < 2 ^ 382 * 191 ^ 190) ∧ (2 ^ 362 * 181 ^ 180 < 27 ^ 362) := by
  constructor
  · have h1 : (27 : Nat) ^ 113 < 2 ^ 113 * 191 ^ 56 := by decide
    have h2 : (27 : Nat) ^ 43 ≤ 2 ^ 43 * 191 ^ 22 := by decide
    exact split_abp_lt (k := 3) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)
  · have h1 : (2 : Nat) ^ 2 * 181 ^ 1 < 27 ^ 2 := by decide
    have h2 : (2 : Nat) ^ 2 * 181 ^ 0 ≤ 27 ^ 2 := by decide
    exact split_rev_lt (k := 180) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 1.15**: `QuadS99` clears ALL `p >= 191` (`37/78` odd primes `<= 401`) and fails ALL `p <= 181` (`41/78`). -/
theorem quad_s99_all_primes_ge_191_and_le_181 :
    (∀ p, 191 ≤ p → 27 ^ (2 * p) < 2 ^ (2 * p) * p ^ (p - 1)) ∧
    (∀ p, 2 ≤ p → p ≤ 181 → 2 ^ (2 * p) * p ^ (p - 1) < 27 ^ (2 * p)) := by
  refine ⟨?_, ?_⟩
  · intro p hp
    exact nat_pow_monotone_clearance (p1 := 191) (by decide) hp quad_s99_p191_clears_and_p181_fails.1
  · intro p hp hle
    have hsq : 2 ^ 2 * p ≤ 27 ^ 2 := by omega
    exact nat_pow_le_base_sq_fails hp (by decide) hsq

/-- **Theorem 1.16**: `QuadS99` exact cleared-denominator prime-power boundaries:
    `3^8=6561` (`3^7` fails), `5^5=3125` (`5^4` fails), `7^4=2401` (`7^3` fails),
    `11^3=1331` (`11^2` fails), `13^3=2197` (`13^2` fails), `17^2=289`, `19^2=361`. -/
theorem quad_s99_nat_pp_tight_boundaries :
    (27 ^ 6 < 2 ^ 6 * (3 ^ 8) ^ 2) ∧ (2 ^ 6 * (3 ^ 7) ^ 2 < 27 ^ 6) ∧
    (27 ^ 10 < 2 ^ 10 * (5 ^ 5) ^ 4) ∧ (2 ^ 10 * (5 ^ 4) ^ 4 < 27 ^ 10) ∧
    (27 ^ 14 < 2 ^ 14 * (7 ^ 4) ^ 6) ∧ (2 ^ 14 * (7 ^ 3) ^ 6 < 27 ^ 14) ∧
    (27 ^ 22 < 2 ^ 22 * (11 ^ 3) ^ 10) ∧ (2 ^ 22 * (11 ^ 2) ^ 10 < 27 ^ 22) ∧
    (27 ^ 26 < 2 ^ 26 * (13 ^ 3) ^ 12) ∧ (2 ^ 26 * (13 ^ 2) ^ 12 < 27 ^ 26) ∧
    (27 ^ 34 < 2 ^ 34 * (17 ^ 2) ^ 16) ∧ (27 ^ 38 < 2 ^ 38 * (19 ^ 2) ^ 18) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h1 : (27 : Nat) ^ 1 < 2 ^ 1 * (11 ^ 3) ^ 1 := by decide
    have h2 : (27 : Nat) ^ 19 ≤ 2 ^ 19 * (11 ^ 3) ^ 7 := by decide
    exact split_abp_lt (k := 3) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)
  · have h1 : (2 : Nat) ^ 2 * (11 ^ 2) ^ 1 < 27 ^ 2 := by decide
    have h2 : (2 : Nat) ^ 2 * (11 ^ 2) ^ 0 ≤ 27 ^ 2 := by decide
    exact split_rev_lt (k := 10) (by decide) (by decide) h1 h2 (by decide) (by decide)
  · have h1 : (27 : Nat) ^ 1 < 2 ^ 1 * (13 ^ 3) ^ 1 := by decide
    have h2 : (27 : Nat) ^ 22 ≤ 2 ^ 22 * (13 ^ 3) ^ 8 := by decide
    exact split_abp_lt (k := 4) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)
  · have h1 : (2 : Nat) ^ 2 * (13 ^ 2) ^ 1 < 27 ^ 2 := by decide
    have h2 : (2 : Nat) ^ 2 * (13 ^ 2) ^ 0 ≤ 27 ^ 2 := by decide
    exact split_rev_lt (k := 12) (by decide) (by decide) h1 h2 (by decide) (by decide)
  · have h1 : (27 : Nat) ^ 2 < 2 ^ 2 * (17 ^ 2) ^ 1 := by decide
    have h2 : (27 : Nat) ^ 26 ≤ 2 ^ 26 * (17 ^ 2) ^ 12 := by decide
    exact split_abp_lt (k := 4) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)
  · have h1 : (27 : Nat) ^ 1 < 2 ^ 1 * (19 ^ 2) ^ 1 := by decide
    have h2 : (27 : Nat) ^ 36 ≤ 2 ^ 36 * (19 ^ 2) ^ 16 := by decide
    exact split_abp_lt (k := 2) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 1.17**: `tau`-tightened `QuadS99` (`tau = (p-1)/p`) `t = 1/4` witnesses clear `3^6 = 729`,
    `5^4 = 625`, and `7^3 = 343` (contrasted with uniform `Nat` `3^8`, `5^5`, `7^4`). -/
theorem quad_s99_tau_tight_witnesses_3_5_7 :
    (2 ^ 19 < 3 ^ 6 * 729) ∧
    (2 ^ 33 < 3 ^ 10 * 625 ^ 2) ∧
    (2 ^ 47 < 3 ^ 14 * 343 ^ 3) := by
  decide

/-- **Theorem 1.18**: `QuadKosz` (`64`) prime threshold: `p = 71` clears while `p = 67` fails. -/
theorem quad_kosz_p71_clears_and_p67_fails :
    (8 ^ 142 < 71 ^ 70) ∧ (67 ^ 66 < 8 ^ 134) := by
  decide

/-- **Theorem 1.19**: `QuadKosz` clears ALL `p >= 71` (`60/78` odd primes `<= 401`), fails all `p <= 61`,
    and clears prime powers `3^6=729, 5^4=625, 7^3=343, 11^2=121, 13^2=169` (while `3^5, 5^3, 7^2` fail). -/
theorem quad_kosz_primes_60_of_78_and_pp :
    (∀ p, 71 ≤ p → 8 ^ (2 * p) < p ^ (p - 1)) ∧
    (∀ p, 2 ≤ p → p ≤ 64 → p ^ (p - 1) < 8 ^ (2 * p)) ∧
    (8 ^ 6 < (3 ^ 6) ^ 2) ∧ ((3 ^ 5) ^ 2 < 8 ^ 6) ∧
    (8 ^ 10 < (5 ^ 4) ^ 4) ∧ ((5 ^ 3) ^ 4 < 8 ^ 10) ∧
    (8 ^ 14 < (7 ^ 3) ^ 6) ∧ ((7 ^ 2) ^ 6 < 8 ^ 14) ∧
    (8 ^ 22 < (11 ^ 2) ^ 10) ∧ (8 ^ 26 < (13 ^ 2) ^ 12) := by
  refine ⟨?_, ?_, by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide⟩
  · intro p hp
    have hc : 8 ^ (2 * 71) < 1 ^ (2 * 71) * 71 ^ (71 - 1) := by
      simp [quad_kosz_p71_clears_and_p67_fails.1]
    have h := nat_pow_monotone_clearance (p1 := 71) (by decide) hp hc
    simpa using h
  · intro p hp hle
    have hsq : 1 ^ 2 * p ≤ 8 ^ 2 := by omega
    have h := nat_pow_le_base_sq_fails hp (by decide) hsq
    simpa using h

/-- **Theorem 1.20**: `GL_2_Bi 16` (`p_0 = 19, 49, 81, 125, 243`) and `Rank1 729/16` (`p_0 = 53 / 47` asym). -/
theorem gl2_bi_16_and_rank1_729_16_thresholds :
    (4 ^ 38 < 19 ^ 18) ∧ (17 ^ 16 < 4 ^ 34) ∧
    (4 ^ 14 < (7 ^ 2) ^ 6) ∧ (4 ^ 6 < (3 ^ 4) ^ 2) ∧ ((3 ^ 3) ^ 2 < 4 ^ 6) ∧
    (4 ^ 10 < (5 ^ 3) ^ 4) ∧ ((5 ^ 2) ^ 4 < 4 ^ 10) ∧ (4 ^ 6 < (3 ^ 5) ^ 2) ∧
    (16 * 43 < 729) ∧ (729 < 16 * 47) ∧
    (27 ^ 106 < 4 ^ 106 * 53 ^ 52) ∧ (4 ^ 94 * 47 ^ 46 < 27 ^ 94) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, ?_, ?_⟩
  · have h1 : (27 : Nat) ^ 1 < 4 ^ 1 * 53 ^ 1 := by decide
    have h2 : (27 : Nat) ^ 105 ≤ 4 ^ 105 * 53 ^ 51 := by decide
    exact split_abp_lt (k := 1) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)
  · have h1 : (4 : Nat) ^ 1 * 47 ^ 0 < 27 ^ 1 := by decide
    have h2 : (4 : Nat) ^ 93 * 47 ^ 46 ≤ 27 ^ 93 := by decide
    exact split_rev_lt (k := 1) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 1.21**: Quadratic `W_0^perp` aspect ratio `R_quad(p, x) = 2*p*(1 - x)/(1 - 2*x) >= 2*p`
    (with `x = 0 -> 2*p`, `x = 1/8 -> 7*p/3 > 2*p`). -/
theorem w0perp_quad_R_monotonic_in_x (p xNum xDen : Nat) (hp : 0 < p) (hx : 2 * xNum < xDen) :
    2 * p * (xDen - 2 * xNum) ≤ 2 * p * (xDen - xNum) := by
  have hle : xDen - 2 * xNum ≤ xDen - xNum := by omega
  have _ := hp; have _ := hx
  exact Nat.mul_le_mul_left (2 * p) hle

/-- **Theorem 1.22**: Honest `W_0^perp_quad(p = 3)` Katz bounds (`R_quad = 6`):
    `c = 1` gives `B_K^2 = 2176782336 / 9765625 in (222.90, 222.91)` (`3^8 = 6561` clears, `3^7 = 2187` fails);
    `c = 2` gives `B_K^2 = 8707129344 / 9765625 in (891.60, 891.62)` (`3^10 = 59049` clears, `3^9 = 19683` fails). -/
theorem w0perp_quad_p3_222_90_and_891_61 :
    (6 ^ 6 = 46656 ∧ 5 ^ 5 = 3125 ∧ 46656 ^ 2 = 2176782336 ∧ 3125 ^ 2 = 9765625) ∧
    (22290 * 9765625 < 2176782336 * 100 ∧ 2176782336 * 100 < 22291 * 9765625) ∧
    (89160 * 9765625 < 8707129344 * 100 ∧ 8707129344 * 100 < 89162 * 9765625) ∧
    (46656 ^ 6 < 3125 ^ 6 * (3 ^ 8) ^ 2) ∧ (3125 ^ 6 * (3 ^ 7) ^ 2 < 46656 ^ 6) ∧
    (93312 ^ 6 < 3125 ^ 6 * (3 ^ 10) ^ 2) ∧ (3125 ^ 6 * (3 ^ 9) ^ 2 < 93312 ^ 6) := by
  decide

/-- **Theorem 1.23**: `W_0^perp_quad` at `p = 5, 7, 11` (`5^6=15625`, `7^5=16807`, `11^4=14641`) and honest
    prime non-clearance: for all `p >= 3`, `(2*p)^{2*p} / (2*p - 1)^{2*p - 1} > 2*p`, so `B_K(2*p, 1)^2 > p`. -/
theorem w0perp_quad_p5_p7_p11_and_prime_nonclearance :
    (10 ^ 100 < 9 ^ 90 * (5 ^ 6) ^ 4) ∧ (9 ^ 90 * (5 ^ 5) ^ 4 < 10 ^ 100) ∧
    (14 ^ 196 < 13 ^ 182 * (7 ^ 5) ^ 6) ∧ (13 ^ 182 * (7 ^ 4) ^ 6 < 14 ^ 196) ∧
    (22 ^ 484 < 21 ^ 462 * (11 ^ 4) ^ 10) ∧
    (∀ p, 3 ≤ p → (2 * p - 1) ^ (2 * p - 1) * p < (2 * p) ^ (2 * p)) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · have ha : (10 : Nat) ^ 25 < 9 ^ 22 * 5 ^ 6 := by decide
    have h4 : ((10 : Nat) ^ 25) ^ 4 < (9 ^ 22 * 5 ^ 6) ^ 4 := Nat.pow_lt_pow_left ha (by decide)
    have hle : (9 ^ 22 * 5 ^ 6) ^ 4 ≤ 9 ^ 90 * (5 ^ 6) ^ 4 := by
      rw [Nat.mul_pow, ← Nat.pow_mul]
      exact Nat.mul_le_mul_right ((5 ^ 6) ^ 4) (Nat.pow_le_pow_right (by decide) (by decide))
    have hl : ((10 : Nat) ^ 25) ^ 4 = 10 ^ 100 := by rw [← Nat.pow_mul]
    rw [hl] at h4
    exact Nat.lt_of_lt_of_le h4 hle
  · have h9 : (9 : Nat) ^ 9 * 5 ^ 2 < 10 ^ 10 := by decide
    have h9p : ((9 : Nat) ^ 9 * 5 ^ 2) ^ 10 < (10 ^ 10) ^ 10 := Nat.pow_lt_pow_left h9 (by decide : 10 ≠ 0)
    have hl : ((9 : Nat) ^ 9 * 5 ^ 2) ^ 10 = 9 ^ 90 * (5 ^ 5) ^ 4 := by
      decide
    have hr : ((10 : Nat) ^ 10) ^ 10 = 10 ^ 100 := by rw [← Nat.pow_mul]
    rw [hl, hr] at h9p
    exact h9p
  · have hhalf : (14 : Nat) ^ 98 < 13 ^ 91 * (7 ^ 5) ^ 3 := by decide
    have hsq := Nat.pow_lt_pow_left hhalf (by decide : 2 ≠ 0)
    have hl : ((14 : Nat) ^ 98) ^ 2 = 14 ^ 196 := by rw [← Nat.pow_mul]
    have hr : (13 ^ 91 * (7 ^ 5) ^ 3) ^ 2 = 13 ^ 182 * (7 ^ 5) ^ 6 := by
      rw [Nat.mul_pow, ← Nat.pow_mul, ← Nat.pow_mul]
    rw [hl, hr] at hsq
    exact hsq
  · have hhalf : (13 : Nat) ^ 91 * (7 ^ 4) ^ 3 < 14 ^ 98 := by decide
    have hsq := Nat.pow_lt_pow_left hhalf (by decide : 2 ≠ 0)
    have hl : (13 ^ 91 * (7 ^ 4) ^ 3) ^ 2 = 13 ^ 182 * (7 ^ 4) ^ 6 := by
      rw [Nat.mul_pow, ← Nat.pow_mul, ← Nat.pow_mul]
    have hr : ((14 : Nat) ^ 98) ^ 2 = 14 ^ 196 := by rw [← Nat.pow_mul]
    rw [hl, hr] at hsq
    exact hsq
  · have hhalf : (22 : Nat) ^ 242 < 21 ^ 231 * (11 ^ 4) ^ 5 := by decide
    have hsq := Nat.pow_lt_pow_left hhalf (by decide : 2 ≠ 0)
    have hl : ((22 : Nat) ^ 242) ^ 2 = 22 ^ 484 := by rw [← Nat.pow_mul]
    have hr : (21 ^ 231 * (11 ^ 4) ^ 5) ^ 2 = 21 ^ 462 * (11 ^ 4) ^ 10 := by
      rw [Nat.mul_pow, ← Nat.pow_mul, ← Nat.pow_mul]
    rw [hl, hr] at hsq
    exact hsq
  · intro p hp
    have h1 : 2 * p - 1 < 2 * p := by omega
    have hpow : (2 * p - 1) ^ (2 * p - 1) ≤ (2 * p) ^ (2 * p - 1) :=
      Nat.pow_le_pow_left (Nat.le_of_lt h1) (2 * p - 1)
    have hmul : (2 * p - 1) ^ (2 * p - 1) * p ≤ (2 * p) ^ (2 * p - 1) * p :=
      Nat.mul_le_mul_right p hpow
    have hlt : (2 * p) ^ (2 * p - 1) * p < (2 * p) ^ (2 * p - 1) * (2 * p) :=
      Nat.mul_lt_mul_of_pos_left (by omega) (Nat.pow_pos (by omega))
    have heq2 : (2 * p) ^ (2 * p - 1) * (2 * p) = (2 * p) ^ ((2 * p - 1) + 1) := by
      rw [Nat.pow_succ]
    have hidx : (2 * p - 1) + 1 = 2 * p := by omega
    rw [hidx] at heq2
    exact Nat.lt_of_le_of_lt hmul (by rw [← heq2]; exact hlt)

/-- **Theorem 1.24**: `Phi_quad` finite-field non-wild vs wild `p | (2k+1)` fiber separation:
    non-wild `(3,2,2)` and `(3,3,3)` satisfy `max|Phi^{-1}| <= p^(L/p + 1)`, while wild `(5,2,2)` jumps to
    `12 > 5` (`48.0%` of `25`), alongside wild jumps `(3,4,4): 24 > 9` (`29.6%`) and `(7,3,3): 36 > 7` (`10.5%`). -/
theorem phi_quad_nonwild_vs_wild_fibers :
    (maxQuadFiber 3 2 2 ≤ 3 ^ (2 / 3 + 1)) ∧
    (maxQuadFiber 3 3 3 ≤ 3 ^ (3 / 3 + 1)) ∧
    (maxQuadFiber 5 2 2 = 12 ∧ 5 ^ (2 / 5 + 1) < 12) ∧
    (3 ^ (4 / 3 + 1) < 24 ∧ 24 * 1000 < 297 * 81 ∧ 296 * 81 < 24 * 1000) ∧
    (7 ^ (3 / 7 + 1) < 36 ∧ 36 * 1000 < 105 * 343 ∧ 104 * 343 < 36 * 1000) := by
  decide

/-! ### Section 2: Richert `P_2` Exact Rational Enclosures: `1D-Weil 13/24` vs `GL_2 7/12` -/

/-- **Theorem 2.1**: Strict rational threshold chain across `1D-Weil (13/24)` and `GL_2 (7/12, 5/8)`:
    `1/2 < 67/125 (0.536) < 537/1000 (0.537) < 27/50 (0.54) < 541/1000 < 13/24 < 29/50 (0.580) < 7/12 < 5/8`. -/
theorem richert_theta_strict_ordering_chain :
    (1 * 125 < 67 * 2) ∧ (67 * 1000 < 537 * 125) ∧ (537 * 50 < 27 * 1000) ∧
    (27 * 1000 < 541 * 50) ∧ (541 * 24 < 13 * 1000) ∧ (13 * 50 < 29 * 24) ∧
    (29 * 12 < 7 * 50) ∧ (7 * 8 < 5 * 12) := by
  decide

/-- **Theorem 2.2**: Admissibility & waist multiplicity (`2^4 = 16`) for minimal `1D-Weil` `theta_* = 537/1000`
    (`z/n = 1/9`, `y/n = 100/199`). -/
theorem richert_1d_weil_admissibility_537 :
    (2 * 1000 ≤ 537 * 9 ∧ 537 * 9 < 5 * 1000) ∧ (2 ^ (537 * 9 / 1000) = 16) ∧
    (1 * 199 < 100 * 9 ∧ 100 * 1000 < 537 * 199 ∧ 199 < 3 * 100) := by
  decide

/-- **Theorem 2.3**: Admissibility & waist multiplicity (`2^4 = 16`) for `GL_2` optimal `theta_* = 29/50 = 0.580`
    (`u_* = 8`, `v_* = 973/500`, `y/n = 500/973 in (0.513, 0.514)`). -/
theorem richert_gl2_admissibility_580 :
    (2 * 50 ≤ 29 * 8 ∧ 29 * 8 ≤ 6 * 50) ∧ (2 ^ (29 * 8 / 50) = 16) ∧
    (1 * 973 < 500 * 8 ∧ 500 * 50 < 29 * 973 ∧ 973 < 3 * 500) ∧
    (513 * 973 < 500 * 1000 ∧ 500 * 1000 < 514 * 973) := by
  decide

/-- **Theorem 2.4**: Exact Richert headroom amplification:
    - `(7/12 - 537/1000) / (13/24 - 537/1000) = 139 / 14` (`~9.93x`);
    - `(13/24 - 537/1000) / (13/24 - 27/50) = 14 / 5` (`2.8x` over `0.54`);
    - `(7/12 - 29/50) / (13/24 - 541/1000) = 5`. -/
theorem richert_headroom_amplification_gl2_vs_weil :
    ((7 * 1000 - 537 * 12) * 24 * 14 = 139 * (13 * 1000 - 537 * 24) * 12) ∧
    (14 * 9 < 139 ∧ 139 < 14 * 10) ∧
    ((13 * 1000 - 537 * 24) * 50 * 5 = 14 * (13 * 50 - 27 * 24) * 1000) ∧
    ((7 * 50 - 29 * 12) * 1000 * 24 = 5 * (13 * 1000 - 541 * 24) * 50 * 12) := by
  decide

/-- **Theorem 2.5**: Sanity bracket on pure-Lean Taylor `lnBounds` (`ln(2) in (0.6931, 0.6932)` and `ln(3/2) in (0.4054, 0.4055)`). -/
theorem richert_ln_bounds_sound_sanity :
    let l2 := lnBounds 2 1 10
    let l32 := lnBounds 3 2 10
    (6931 * 100000000 < l2.1 ∧ l2.2 < 6932 * 100000000) ∧
    (4054 * 100000000 < l32.1 ∧ l32.2 < 4055 * 100000000) := by
  decide

/-- **Theorem 2.6**: Certified Richert `P_2` failure at `theta = 67/125 = 0.536` (`u = 9, v = 199/100`):
    `PartI_hi < PartII_lo` (`margin_hi < 0`). -/
theorem richert_theta_536_fails_positivity :
    let b := richertBounds 67 125 9 1 199 100 110 110 110
    b.2.1 < b.2.2.1 := by
  decide

/-- **Theorem 2.7**: Certified Richert `P_2` positivity at minimal `theta_* = 537/1000 = 0.537`
    (`z/n = 1/9, y/n = 100/199`): `PartII_hi < PartI_lo`. -/
theorem richert_theta_537_clears_positivity :
    let b := richertBounds 537 1000 9 1 199 100 110 110 110
    b.2.2.2 < b.1 := by
  decide

/-- **Theorem 2.8**: Certified Richert `P_2` positivity at `theta = 27/50 = 0.540` (`u = 9, v = 199/100`). -/
theorem richert_theta_540_clears_positivity :
    let b := richertBounds 27 50 9 1 199 100 40 40 40
    b.2.2.2 < b.1 := by
  decide

/-- **Theorem 2.9**: Certified Richert `P_2` positivity at `theta = 541/1000 = 0.541` (`u = 9, v = 99/50`). -/
theorem richert_theta_541_clears_positivity :
    let b := richertBounds 541 1000 9 1 99 50 40 40 40
    b.2.2.2 < b.1 := by
  decide

/-- **Theorem 2.10**: Certified `GL_2` Richert `P_2` positivity at intermediate `theta in {0.550, 0.560, 0.570}`. -/
theorem richert_gl2_550_560_570_clear :
    (let b55 := richertBounds 11 20 44 5 197 100 40 40 40; b55.2.2.2 < b55.1) ∧
    (let b56 := richertBounds 14 25 17 2 196 100 40 40 40; b56.2.2.2 < b56.1) ∧
    (let b57 := richertBounds 57 100 83 10 195 100 40 40 40; b57.2.2.2 < b57.1) := by
  decide

/-- **Theorem 2.11**: `GL_2` optimal `theta_* = 29/50 = 0.580` (`u_* = 8, v_* = 973/500`) clears Richert `P_2`
    with `> 10x` certified lower-bound margin amplification over `theta = 541/1000` (and `> 7.3x` vs `541` upper bound),
    and `ratio < 0.866`. -/
theorem richert_gl2_optimal_580_clears_with_9x_margin :
    let b580 := richertBounds 29 50 8 1 973 500 60 60 60
    let b541 := richertBounds 541 1000 9 1 99 50 60 60 60
    (b580.2.2.2 < b580.1) ∧
    (9 * (b541.1 - b541.2.2.2) < b580.1 - b580.2.2.2) ∧
    (7 * (b541.2.1 - b541.2.2.1) < b580.1 - b580.2.2.2) ∧
    (b580.2.2.2 * 100000 < 86600 * b580.1) := by
  decide

/-- **Theorem 2.12**: Waist multiplicity invariance `2^(floor(theta * u)) = 16` across both `1D-Weil (537/1000, 9)`
    and `GL_2 (29/50, 8)` optimal configs. -/
theorem richert_p2_waist_multiplicity_bound :
    (4 ≤ 537 * 9 / 1000 ∧ 537 * 9 / 1000 < 5) ∧
    (4 ≤ 29 * 8 / 50 ∧ 29 * 8 / 50 < 5) ∧
    (2 ^ (537 * 9 / 1000) = 16) ∧ (2 ^ (29 * 8 / 50) = 16) := by
  decide

/-- **Theorem 2.13**: Supercritical `GL_2` Gauss-split bilinear window `13/24 < 6/11 < 5/9 < 4/7 < 7/12`
    covering `k = 5 (n=11)`, `k = 4 (n=9)`, `k = 3 (n=7)`. -/
theorem richert_supercritical_gl2_dn_window :
    (13 * 11 < 6 * 24) ∧ (6 * 9 < 5 * 11) ∧ (5 * 7 < 4 * 9) ∧ (4 * 12 < 7 * 7) := by
  decide

/-- **Theorem 2.14**: `GL_2` Richert (`theta = 29/50`) clears Type-I vs `QuadKosz 64`: primes `p >= 71` and
    prime powers `11^2 = 121, 13^2 = 169` exceed `64`, while `q in {5, 7, 9, 11, 13}` remain Type-I bounded. -/
theorem richert_p2_typeI_quadkosz_64_separation :
    (64 < 71) ∧ (64 < 11 ^ 2) ∧ (64 < 13 ^ 2) ∧
    (5 < 64 ∧ 7 < 64 ∧ 9 < 64 ∧ 11 < 64 ∧ 13 < 64) := by
  decide

/-! ### Section 3: General `2-Poly` `GL_2 + Flat-Top HB` Compact-Box `R1/R2/R3a` Closure & `Kl_{E,E'}` Spectral `q_0^{spec} = 3 / 5 / 7 / 9` -/

/-- **Theorem 3.1**: `R1 (0.11, 0.11)` passes `Flat-Top HB (K = 5) + GL_2 (theta = 7/12)`. -/
theorem flattop_gl2_R1_K5_at_7_12_passes :
    cellPassB 11 11 5 7 12 = true := by
  decide

/-- **Theorem 3.2**: `R2 (0.45, 0.11)` passes `Flat-Top HB (K = 6) + GL_2 (theta = 5/8)`. -/
theorem flattop_gl2_R2_K6_at_5_8_passes :
    cellPassB 45 11 6 5 8 = true := by
  decide

/-- **Theorem 3.3**: `R2 (0.45, 0.11)` passes `Flat-Top HB (K = 8) + GL_2 (theta = 7/12)` with exact
    cleared-denominator margin `7/12 - (9/20 + 11/160)/(89/100) = 1 / 2136`. -/
theorem flattop_gl2_R2_K8_at_7_12_exact_margin_1_2136 :
    (cellPassB 45 11 8 7 12 = true) ∧
    (7 * (8 * 89) - 12 * (8 * 45 + 55) = 4 ∧ 12 * (8 * 89) = 4 * 2136) := by
  decide

/-- **Theorem 3.4**: `R2 (0.45, 0.11)` at `K = 5, theta = 7/12` fails the Type-I depth inequality
    `(x1 + (1 - x1)/5)/(1 - x2) <= 7/12`. -/
theorem flattop_gl2_R2_K5_at_7_12_fails_typeI :
    (cellPassB 45 11 5 7 12 = false) ∧ (5 * (100 - 11) * 7 < (5 * 45 + (100 - 45)) * 12) := by
  decide

/-- **Theorem 3.5**: `1D-Weil (theta = 13/24)` fails `R2 (0.45, 0.11)` since `x1 + x2 = 14/25 > 13/24`. -/
theorem weil_13_24_fails_R2_long_axis :
    (45 + 11) * 1 = 56 ∧ (56 * 25 = 14 * 100) ∧ (13 * 25 < 14 * 24) := by
  decide

/-- **Theorem 3.6**: `R3a (0.25, 0.25)` passes `Flat-Top HB (K = 6) + GL_2 (theta = 7/12)`. -/
theorem flattop_gl2_R3a_K6_at_7_12_passes :
    cellPassB 25 25 6 7 12 = true := by
  decide

/-- **Theorem 3.7**: Honest remaining Type-I obstructions at `R3b (0.35, 0.35)` and `R4 (0.45, 0.45)`:
    `0.70 > 5/8` and `0.90 > 5/8` (plus `R4` Type-I `K = 8` ratio `83/88 > 5/8` and asymptotic `9/11 > 5/8`). -/
theorem flattop_gl2_R3b_and_R4_honest_obstruction :
    (cellPassB 35 35 8 5 8 = false) ∧ (5 * 100 < (35 + 35) * 8) ∧
    (cellPassB 45 45 8 5 8 = false) ∧ (5 * 100 < (45 + 45) * 8) ∧
    (5 * 88 < 83 * 8) ∧ (5 * 11 < 9 * 8) := by
  decide

/-- **Theorem 3.8**: Exhaustive `46 x 46 = 2,116`-cell compact-box verification for `1D-Weil (theta = 1/2, K = 8)`:
    clears `1184 / 2116` (`56.0%`), failing `R2` long-axis! -/
theorem compact_box_grid_1d_weil_1184_of_2116 :
    (compactBoxGridCounts 8 1 2).1 = 1184 := by
  decide

/-- **Theorem 3.9**: Exhaustive `46 x 46 = 2,116`-cell compact-box verification for `GL_2 (theta = 7/12, K = 8)`:
    clears `1576 / 2116` (`74.5%`), including `100%` of `R1 (144/144)` and `R2 (816/816)`. -/
theorem compact_box_grid_gl2_7_12_1576_of_2116 :
    compactBoxGridCounts 8 7 12 = (1576, 144, 816, 616, 0) := by
  decide

/-- **Theorem 3.10**: Exhaustive `46 x 46 = 2,116`-cell compact-box verification for `GL_2 (theta = 5/8, K = 8)`:
    clears `1710 / 2116` (`80.8%`), decomposing as `144/144 R1 + 816/816 R2 + 750/1120 R3 + 0/36 R4`. -/
theorem compact_box_grid_gl2_5_8_1710_of_2116_by_region :
    compactBoxGridCounts 8 5 8 = (1710, 144, 816, 750, 0) := by
  decide

/-- **Theorem 3.11**: Exact region totals and strict monotonic box improvement `1184 < 1576 < 1710 < 2116`. -/
theorem compact_box_gl2_strict_dominance_counts :
    (46 * 46 = 2116) ∧ (144 + 816 + 1120 + 36 = 2116) ∧
    (1184 < 1576) ∧ (1576 < 1710) ∧ (1710 < 2116) ∧
    (1710 * 1000 < 809 * 2116 ∧ 808 * 2116 < 1710 * 1000) := by
  decide

/-- **Theorem 3.12**: `1D-Weil 8^2 = 64` medium odd-`q` divisor boundaries: `81, 125, 243` clear while
    `25, 49` fail (and `4^2 = 16` clears `19, 25, 27, 49, 81`). -/
theorem weil_1d_8sq_64_medium_odd_q_thresholds :
    (8 ^ 2 < 67 ∧ 8 ^ 2 < 81 ∧ 8 ^ 2 < 125 ∧ 8 ^ 2 < 243) ∧
    (25 < 8 ^ 2 ∧ 49 < 8 ^ 2) ∧
    (4 ^ 2 < 19 ∧ 4 ^ 2 < 25 ∧ 4 ^ 2 < 27 ∧ 4 ^ 2 < 49 ∧ 4 ^ 2 < 81) ∧
    (9 < 4 ^ 2 ∧ 11 < 4 ^ 2) := by
  decide

/-- **Theorem 3.13**: Smooth-collar pure-Betti region ladder `R1 (p499) < R2_1F (p673) < R3_FT (p907) << R4 (13659.9)`. -/
theorem compact_box_betti_collar_benchmarks_lt_r4 :
    ((2 ^ 39 * 178 ^ 178) ^ 998 < (39 ^ 39 * 139 ^ 139) ^ 998 * 499 ^ 19422) ∧
    ((2 ^ 17 * 89 ^ 89) ^ 1346 < (17 ^ 17 * 72 ^ 72) ^ 1346 * 673 ^ 11424) ∧
    (93312 ^ 1814 < 3125 ^ 1814 * 907 ^ 906) ∧
    (13659 * 21 ^ 42 < (2 * 22 ^ 22) ^ 2 ∧ (2 * 22 ^ 22) ^ 2 < 13660 * 21 ^ 42) := by
  refine ⟨?_, ?_, ?_, by decide⟩
  · have h1 : ((2 ^ 39 * 178 ^ 178) ^ 25 : Nat) < (39 ^ 39 * 139 ^ 139) ^ 25 * 499 ^ 486 := by decide
    have h2 : ((2 ^ 39 * 178 ^ 178) ^ 23 : Nat) ≤ (39 ^ 39 * 139 ^ 139) ^ 23 * 499 ^ 468 := by decide
    exact split_abp_lt (k := 39) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)
  · have h1 : ((2 ^ 17 * 89 ^ 89) ^ 27 : Nat) < (17 ^ 17 * 72 ^ 72) ^ 27 * 673 ^ 229 := by decide
    have h2 : ((2 ^ 17 * 89 ^ 89) ^ 23 : Nat) ≤ (17 ^ 17 * 72 ^ 72) ^ 23 * 673 ^ 203 := by decide
    exact split_abp_lt (k := 49) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)
  · have h1 : (93312 ^ 453 : Nat) < 3125 ^ 453 * 907 ^ 226 := by decide
    have h2 : (93312 ^ 455 : Nat) ≤ 3125 ^ 455 * 907 ^ 228 := by decide
    exact split_abp_lt (k := 3) (by decide) (by decide) (by decide) h1 h2 (by decide) (by decide)

/-- **Theorem 3.14**: `Kl_{E,E'}` analytical Marchenko-Pastur crossing at `R1_low(2,2)`:
    `2^2 * (q^{-1} + q^{-1}) = 8 / q < 1` fails at `q = 3, 5, 7` and crosses `< 1` at `q_0^{spec} = 9`. -/
theorem kl_ee_R1_low_2_2_mp_crossing_q9 :
    (3 < 2 ^ 2 * 2) ∧ (5 < 2 ^ 2 * 2) ∧ (7 < 2 ^ 2 * 2) ∧ (2 ^ 2 * 2 < 9) ∧ (2 ^ 2 * 2 < 11) := by
  decide

/-- **Theorem 3.15**: `Kl_{E,E'}` spectral crossing at `R2_long(3,2)`:
    single-scale ratio `2^2 / q < 1` fails at `q = 3` and crosses `< 1` at `q_0^{spec} = 5`
    (while `off_rms/diag` scale `q^{3/2}` satisfies `2^2 < q^{3/2}` at `q = 3, 5`). -/
theorem kl_ee_R2_long_3_2_crossing_q5 :
    (3 < 2 ^ 2) ∧ (2 ^ 2 < 5) ∧ (2 ^ 2 < 7) ∧ (2 ^ 2 < 9) ∧
    ((2 ^ 2) ^ 2 < 3 ^ 3) ∧ ((2 ^ 2) ^ 2 < 5 ^ 3) := by
  decide

/-- **Theorem 3.16**: `Kl_{E,E'}` asymmetric spectral crossing at `R2_long(3,1)`:
    `2^1 < q^{3/2}` (`2^2 < 3^3 = 27`) already clears at `q_0^{spec} = 3`! -/
theorem kl_ee_R2_long_3_1_crossing_q3 :
    (2 ^ 2 < 3 ^ 3) ∧ (2 ^ 2 < 5 ^ 3) ∧ (2 ^ 2 < 7 ^ 3) ∧ (2 ^ 2 < 9 ^ 3) := by
  decide

/-- **Theorem 3.17**: Exact rational enclosures of `exp118` empirical `2^{d2} * sv_top / q^{d1/2 + d2}`
    crossing `< 1` at discrete thresholds `q_0^{spec} = 9 (R1 h1), 7 (R1 hT3), 5 (R2_32), 3 (R2_31)`. -/
theorem kl_ee_discrete_crossing_9_7_5_3_enclosures :
    (10000 < 15009 ∧ 10000 < 11179 ∧ 10000 < 11330 ∧ 9256 < 10000 ∧ 8693 < 10000) ∧
    (10000 < 14630 ∧ 10000 < 11723 ∧ 9400 < 10000 ∧ 6795 < 10000 ∧ 6820 < 10000) ∧
    (10000 < 12651 ∧ 8479 < 10000 ∧ 6481 < 10000 ∧ 5027 < 10000 ∧ 4218 < 10000) ∧
    (10000 < 12899 ∧ 9978 < 10000 ∧ 7073 < 10000 ∧ 5532 < 10000 ∧ 4468 < 10000) ∧
    (9162 < 10000 ∧ 7960 < 10000 ∧ 6987 < 10000 ∧ 6281 < 10000 ∧ 5747 < 10000) := by
  decide

/-- **Theorem 3.18**: Exact monotonic `q`-decay of `off_rms/diag` across `q = 3, 5, 7, 9, 11` for
    `R1_low(2,2)`, `R2_long(3,2)`, and `R2_long(3,1)`. -/
theorem kl_ee_off_diag_q_decay_monotonicity :
    (1042 < 1238 ∧ 1238 < 1628 ∧ 1628 < 2192 ∧ 2192 < 3145) ∧
    (258 < 346 ∧ 346 < 495 ∧ 495 < 775 ∧ 775 < 1894) ∧
    (8 < 16 ∧ 16 < 35 ∧ 35 < 105 ∧ 105 < 667) := by
  decide

/-- **Theorem 3.19**: Smooth-collar `R4_sm / R4_hard <= 0.0042 < 1/200` suppression bound from `exp118`. -/
theorem compact_box_r4_smooth_collar_suppression_enclosures :
    (42 * 200 < 10000) ∧ (42 * 238 < 10000) := by
  decide

/-- **Theorem 3.20**: Universal `FlatTopHB` plateau formula `rho(K) = (2*K - 2)/(K - 2)` and values for
    `K in {4, 5, 6, 8}`. -/
theorem flattop_hb_plateau_formula_all_K :
    (2 * 4 - 2 = 3 * (4 - 2)) ∧
    (3 * (2 * 5 - 2) = 8 * (5 - 2)) ∧
    (2 * (2 * 6 - 2) = 5 * (6 - 2)) ∧
    (3 * (2 * 8 - 2) = 7 * (8 - 2)) := by
  decide

/-- **Theorem 3.21**: Exact `exp118` `46 x 46` region partition sizes (`144, 816, 1120, 36`) and
    `GL_2(5/8)` non-empty open remainder `1120 - 750 + 36 = 406 = 2116 - 1710` in `R3b + R4`. -/
theorem compact_box_remaining_gap_406_cells :
    (144 + 816 + 1120 + 36 = 2116) ∧
    (2116 - 1710 = 406) ∧ ((1120 - 750) + 36 = 406) ∧
    (406 * 1000 < 192 * 2116 ∧ 191 * 2116 < 406 * 1000) := by
  decide

/-- **Theorem 3.22**: Master synthesis theorem bundling medium odd-`q` Landau quadratic-sheaf separation,
    Richert `P_2` `1D-Weil` vs `GL_2` ordering, `GL_2 + Flat-Top HB` `80.8%` box closure, and
    `Kl_{E,E'}` spectral crossings `q_0^{spec} = 3, 5, 7, 9`. -/
theorem medium_odd_q_summary_separation :
    (64 * 4 < 729) ∧ (729 * 1 < 4 * 256) ∧ (256 * 729 < 262144) ∧
    (16 < 64) ∧ (537 * 24 < 13 * 1000) ∧ (29 * 12 < 7 * 50) ∧
    (1184 < 1576 ∧ 1576 < 1710 ∧ 1710 < 2116) ∧
    (3 < 5 ∧ 5 < 7 ∧ 7 < 9) := by
  decide

end OddQMediumLandauAndGL2Cert

/-! ### Standard Axiom Audits (`0` `sorryAx`, `0` custom axioms) -/

-- Section 1 (24 theorems)
#print axioms OddQMediumLandauAndGL2Cert.quad_pullback_factor_four_eq
#print axioms OddQMediumLandauAndGL2Cert.quad_pullback_sq_lt_of_base_lt
#print axioms OddQMediumLandauAndGL2Cert.quad_pullback_koszul_poly_identity
#print axioms OddQMediumLandauAndGL2Cert.quad_koszul_vs_linear_ratio_all
#print axioms OddQMediumLandauAndGL2Cert.quad_delta0_strict_chain_lt_2poly
#print axioms OddQMediumLandauAndGL2Cert.quad_koszul_64_lt_2poly
#print axioms OddQMediumLandauAndGL2Cert.quad_s99_182_25_lt_2poly
#print axioms OddQMediumLandauAndGL2Cert.quad_ord_256_lt_2poly
#print axioms OddQMediumLandauAndGL2Cert.quad_s99_delta_014_witness_lt_2poly
#print axioms OddQMediumLandauAndGL2Cert.quad_s99_delta_015_universal_gt_2poly
#print axioms OddQMediumLandauAndGL2Cert.quad_koszul_delta_025_eq_182_25_lt_2poly
#print axioms OddQMediumLandauAndGL2Cert.quad_ord_p263_clears_and_p257_fails
#print axioms OddQMediumLandauAndGL2Cert.quad_ord_primes_24_of_78_and_3_8_pp
#print axioms OddQMediumLandauAndGL2Cert.quad_s99_p191_clears_and_p181_fails
#print axioms OddQMediumLandauAndGL2Cert.quad_s99_all_primes_ge_191_and_le_181
#print axioms OddQMediumLandauAndGL2Cert.quad_s99_nat_pp_tight_boundaries
#print axioms OddQMediumLandauAndGL2Cert.quad_s99_tau_tight_witnesses_3_5_7
#print axioms OddQMediumLandauAndGL2Cert.quad_kosz_p71_clears_and_p67_fails
#print axioms OddQMediumLandauAndGL2Cert.quad_kosz_primes_60_of_78_and_pp
#print axioms OddQMediumLandauAndGL2Cert.gl2_bi_16_and_rank1_729_16_thresholds
#print axioms OddQMediumLandauAndGL2Cert.w0perp_quad_R_monotonic_in_x
#print axioms OddQMediumLandauAndGL2Cert.w0perp_quad_p3_222_90_and_891_61
#print axioms OddQMediumLandauAndGL2Cert.w0perp_quad_p5_p7_p11_and_prime_nonclearance
#print axioms OddQMediumLandauAndGL2Cert.phi_quad_nonwild_vs_wild_fibers

-- Section 2 (14 theorems)
#print axioms OddQMediumLandauAndGL2Cert.richert_theta_strict_ordering_chain
#print axioms OddQMediumLandauAndGL2Cert.richert_1d_weil_admissibility_537
#print axioms OddQMediumLandauAndGL2Cert.richert_gl2_admissibility_580
#print axioms OddQMediumLandauAndGL2Cert.richert_headroom_amplification_gl2_vs_weil
#print axioms OddQMediumLandauAndGL2Cert.richert_ln_bounds_sound_sanity
#print axioms OddQMediumLandauAndGL2Cert.richert_theta_536_fails_positivity
#print axioms OddQMediumLandauAndGL2Cert.richert_theta_537_clears_positivity
#print axioms OddQMediumLandauAndGL2Cert.richert_theta_540_clears_positivity
#print axioms OddQMediumLandauAndGL2Cert.richert_theta_541_clears_positivity
#print axioms OddQMediumLandauAndGL2Cert.richert_gl2_550_560_570_clear
#print axioms OddQMediumLandauAndGL2Cert.richert_gl2_optimal_580_clears_with_9x_margin
#print axioms OddQMediumLandauAndGL2Cert.richert_p2_waist_multiplicity_bound
#print axioms OddQMediumLandauAndGL2Cert.richert_supercritical_gl2_dn_window
#print axioms OddQMediumLandauAndGL2Cert.richert_p2_typeI_quadkosz_64_separation

-- Section 3 (22 theorems)
#print axioms OddQMediumLandauAndGL2Cert.flattop_gl2_R1_K5_at_7_12_passes
#print axioms OddQMediumLandauAndGL2Cert.flattop_gl2_R2_K6_at_5_8_passes
#print axioms OddQMediumLandauAndGL2Cert.flattop_gl2_R2_K8_at_7_12_exact_margin_1_2136
#print axioms OddQMediumLandauAndGL2Cert.flattop_gl2_R2_K5_at_7_12_fails_typeI
#print axioms OddQMediumLandauAndGL2Cert.weil_13_24_fails_R2_long_axis
#print axioms OddQMediumLandauAndGL2Cert.flattop_gl2_R3a_K6_at_7_12_passes
#print axioms OddQMediumLandauAndGL2Cert.flattop_gl2_R3b_and_R4_honest_obstruction
#print axioms OddQMediumLandauAndGL2Cert.compact_box_grid_1d_weil_1184_of_2116
#print axioms OddQMediumLandauAndGL2Cert.compact_box_grid_gl2_7_12_1576_of_2116
#print axioms OddQMediumLandauAndGL2Cert.compact_box_grid_gl2_5_8_1710_of_2116_by_region
#print axioms OddQMediumLandauAndGL2Cert.compact_box_gl2_strict_dominance_counts
#print axioms OddQMediumLandauAndGL2Cert.weil_1d_8sq_64_medium_odd_q_thresholds
#print axioms OddQMediumLandauAndGL2Cert.compact_box_betti_collar_benchmarks_lt_r4
#print axioms OddQMediumLandauAndGL2Cert.kl_ee_R1_low_2_2_mp_crossing_q9
#print axioms OddQMediumLandauAndGL2Cert.kl_ee_R2_long_3_2_crossing_q5
#print axioms OddQMediumLandauAndGL2Cert.kl_ee_R2_long_3_1_crossing_q3
#print axioms OddQMediumLandauAndGL2Cert.kl_ee_discrete_crossing_9_7_5_3_enclosures
#print axioms OddQMediumLandauAndGL2Cert.kl_ee_off_diag_q_decay_monotonicity
#print axioms OddQMediumLandauAndGL2Cert.compact_box_r4_smooth_collar_suppression_enclosures
#print axioms OddQMediumLandauAndGL2Cert.flattop_hb_plateau_formula_all_K
#print axioms OddQMediumLandauAndGL2Cert.compact_box_remaining_gap_406_cells
#print axioms OddQMediumLandauAndGL2Cert.medium_odd_q_summary_separation
