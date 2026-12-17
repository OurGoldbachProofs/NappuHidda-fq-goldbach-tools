import Init

/-!
Pointwise Gram identities on arbitrary finite lists, with multiplicities.
Only Lean Core is used.  The ring is abstract; 'bar' is a supplied
zero-, sum- and product-preserving operation.  When it is complex
conjugation the energy is a Frobenius norm squared.  No complex type,
finite-field transform, phase estimate, or cancellation bound is assumed.

The double-centering operator is unnormalized: for nonempty lists in
characteristic zero, it gives (#rows * #columns) times ordinary centering.
-/
namespace GramPoint

variable {R P B F D I J : Type} [Lean.Grind.CommRing R]

structure Conj (R : Type) [Lean.Grind.CommRing R] where
  bar : R → R
  zero : bar 0 = 0
  add : ∀ a b, bar (a+b) = bar a + bar b
  mul : ∀ a b, bar (a*b) = bar a * bar b

def sigma : List I → (I → R) → R
  | [], _ => 0
  | i :: is, f => f i + sigma is f

theorem sum_congr (xs : List I) (f g : I → R) (h : ∀ i, f i = g i) :
    sigma xs f = sigma xs g := by rw [funext h]

theorem sum_zero (xs : List I) : sigma xs (fun _ => (0 : R)) = 0 := by
  induction xs with
  | nil => rfl
  | cons i xs ih => simp only [sigma, ih]; grind

theorem sum_add (xs : List I) (f g : I → R) :
    sigma xs (fun i => f i + g i) = sigma xs f + sigma xs g := by
  induction xs with
  | nil => simp only [sigma]; grind
  | cons i xs ih => simp only [sigma, ih]; grind

theorem sum_sub (xs : List I) (f g : I → R) :
    sigma xs (fun i => f i - g i) = sigma xs f - sigma xs g := by
  induction xs with
  | nil => simp only [sigma]; grind
  | cons i xs ih => simp only [sigma, ih]; grind

theorem mul_sum (xs : List I) (a : R) (f : I → R) :
    sigma xs (fun i => a * f i) = a * sigma xs f := by
  induction xs with
  | nil => simp only [sigma]; grind
  | cons i xs ih => simp only [sigma, ih]; grind

theorem sum_mul (xs : List I) (f : I → R) (a : R) :
    sigma xs (fun i => f i * a) = sigma xs f * a := by
  induction xs with
  | nil => simp only [sigma]; grind
  | cons i xs ih => simp only [sigma, ih]; grind

theorem bar_sum (z : Conj R) (xs : List I) (f : I → R) :
    z.bar (sigma xs f) = sigma xs (fun i => z.bar (f i)) := by
  induction xs with
  | nil => exact z.zero
  | cons i xs ih => simp only [sigma, z.add, ih]

theorem swap (xs : List I) (ys : List J) (f : I → J → R) :
    sigma xs (fun i => sigma ys (f i)) = sigma ys (fun j => sigma xs (fun i => f i j)) := by
  induction xs with
  | nil => simp only [sigma, sum_zero]
  | cons i xs ih => simp only [sigma, sum_add, ih]

theorem perm_sum {xs ys : List I} (h : xs.Perm ys) (f : I → R) :
    sigma xs f = sigma ys f := by
  induction h with
  | nil => rfl
  | cons a h ih => simp only [sigma, ih]
  | swap a b l => simp only [sigma]; grind
  | trans h₁ h₂ ih₁ ih₂ => exact Eq.trans ih₁ ih₂

theorem map_sum (xs : List I) (g : I → J) (f : J → R) :
    sigma (xs.map g) f = sigma xs (fun i => f (g i)) := by
  induction xs with
  | nil => rfl
  | cons i xs ih => simp only [List.map_cons, sigma, ih]


theorem rotate (ps : List P) (xs : List I) (ys : List J) (f : P → I → J → R) :
    sigma ps (fun p => sigma xs (fun x => sigma ys (f p x))) =
    sigma xs (fun x => sigma ys (fun y => sigma ps (fun p => f p x y))) := by
  induction ps with
  | nil => simp only [sigma, sum_zero]
  | cons p ps ih => simp only [sigma, sum_add, ih]

theorem block_swap (ps : List P) (bs : List B) (xs : List I) (ys : List J)
    (f : P → B → I → J → R) :
    sigma ps (fun p => sigma bs (fun b => sigma xs (fun x => sigma ys (f p b x)))) =
    sigma xs (fun x => sigma ys (fun y =>
      sigma ps (fun p => sigma bs (fun b => f p b x y)))) := by
  induction ps with
  | nil => simp only [sigma, sum_zero]
  | cons p ps ih => simp only [sigma, sum_add, ih, rotate bs xs ys (f p)]

def kernel (fs : List F) (A : P → F → R) (Bv : B → F → R) (c : F → R) (p : P) (b : B) :=
  sigma fs (fun x => A p x * Bv b x * c x)

def gram (z : Conj R) (ps : List P) (A : P → F → R) (x y : F) :=
  sigma ps (fun p => A p x * z.bar (A p y))

def energy (z : Conj R) (ps : List P) (bs : List B) (K : P → B → R) :=
  sigma ps (fun p => sigma bs (fun b => K p b * z.bar (K p b)))

def paired (z : Conj R) (fs : List F) (G H : F → F → R) (c : F → R) :=
  sigma fs (fun x => sigma fs (fun y => G x y * H x y * (c x * z.bar (c y))))

theorem entry_expansion (z : Conj R) (fs : List F) (A : P → F → R) (Bv : B → F → R)
    (c : F → R) (p : P) (b : B) :
    kernel fs A Bv c p b * z.bar (kernel fs A Bv c p b) =
    sigma fs (fun x => sigma fs (fun y =>
      (A p x * z.bar (A p y)) * (Bv b x * z.bar (Bv b y)) * (c x * z.bar (c y)))) := by
  unfold kernel
  rw [bar_sum, ← sum_mul]
  apply sum_congr
  intro x
  rw [← mul_sum]
  apply sum_congr
  intro y
  simp only [z.mul]
  grind

/-- Exact double-Gram formula; valid pointwise for each phase vector c.
    No summation over targets and no absolute values inside the pairing. -/
theorem gram_identity (z : Conj R) (ps : List P) (bs : List B) (fs : List F)
    (A : P → F → R) (Bv : B → F → R) (c : F → R) :
    energy z ps bs (kernel fs A Bv c) =
      paired z fs (gram z ps A) (gram z bs Bv) c := by
  unfold energy paired gram
  simp only [entry_expansion]
  rw [block_swap ps bs fs fs (fun p b x y =>
    (A p x * z.bar (A p y)) * (Bv b x * z.bar (Bv b y)) * (c x * z.bar (c y)))]
  simp only [sum_mul, mul_sum]


/-- At lag d, match x with shift x d (usually x-d). -/
def lag (fs : List F) (G H : F → F → R) (shift : F → D → F) (d : D) :=
  sigma fs (fun x => G x (shift x d) * H x (shift x d))

/-- Group by frequency difference.  Reindexing and the phase law are
    explicit inputs; there is no independence or random-phase assumption. -/
theorem pair_by_lag (z : Conj R) (fs : List F) (ds : List D)
    (G H : F → F → R) (c : F → R) (shift : F → D → F) (phase : D → R)
    (hp : ∀ x, (ds.map (shift x)).Perm fs)
    (hc : ∀ x d, c x * z.bar (c (shift x d)) = phase d) :
    paired z fs G H c = sigma ds (fun d => lag fs G H shift d * phase d) := by
  unfold paired lag
  simp only [← sum_mul]
  rw [swap ds fs (fun d x => G x (shift x d) * H x (shift x d) * phase d)]
  apply sum_congr
  intro x
  rw [← perm_sum (hp x), map_sum]
  simp only [hc]

theorem gram_by_lag (z : Conj R) (ps : List P) (bs : List B)
    (fs : List F) (ds : List D) (A : P → F → R) (Bv : B → F → R)
    (c : F → R) (shift : F → D → F) (phase : D → R)
    (hp : ∀ x, (ds.map (shift x)).Perm fs)
    (hc : ∀ x d, c x * z.bar (c (shift x d)) = phase d) :
    energy z ps bs (kernel fs A Bv c) =
      sigma ds (fun d => lag fs (gram z ps A) (gram z bs Bv) shift d * phase d) := by
  rw [gram_identity]
  exact pair_by_lag z fs ds _ _ c shift phase hp hc

def diff (K : P → B → R) (p p' : P) (b b' : B) :=
  K p b - K p' b - K p b' + K p' b'

def center (ps : List P) (bs : List B) (K : P → B → R) (p : P) (b : B) :=
  sigma ps (fun p' => sigma bs (fun b' => diff K p p' b b'))

def demean (ps : List P) (A : P → F → R) (p : P) (x : F) :=
  sigma ps (fun p' => A p x - A p' x)

/-- A common main term and arbitrary row- or column-only functions
    disappear exactly, without division by the numbers of rows or columns. -/
theorem center_cancel (ps : List P) (bs : List B) (K : P → B → R)
    (main : R) (row : P → R) (col : B → R) :
    center ps bs (fun p b => K p b + main + row p + col b) = center ps bs K := by
  funext p b
  unfold center
  apply sum_congr
  intro p'
  apply sum_congr
  intro b'
  unfold diff
  grind

theorem diff_kernel (fs : List F) (A : P → F → R) (Bv : B → F → R)
    (c : F → R) (p p' : P) (b b' : B) :
    diff (kernel fs A Bv c) p p' b b' =
      sigma fs (fun x => (A p x - A p' x) * (Bv b x - Bv b' x) * c x) := by
  unfold diff kernel
  rw [← sum_sub, ← sum_sub, ← sum_add]
  apply sum_congr
  intro x
  grind

/-- Double centering factors through the two feature arrays. -/
theorem center_kernel (ps : List P) (bs : List B) (fs : List F)
    (A : P → F → R) (Bv : B → F → R) (c : F → R) :
    center ps bs (kernel fs A Bv c) =
      kernel fs (demean ps A) (demean bs Bv) c := by
  funext p b
  unfold center kernel demean
  change sigma ps (fun p' => sigma bs (fun b' => diff (kernel fs A Bv c) p p' b b')) = _
  simp only [diff_kernel]
  rw [← rotate fs ps bs (fun x p' b' =>
    (A p x - A p' x) * (Bv b x - Bv b' x) * c x)]
  simp only [sum_mul, mul_sum]


/-- The two previous identities combined, allowing nuisance terms
    in the input and grouping the result by lag. -/
theorem centered_by_lag (z : Conj R) (ps : List P) (bs : List B)
    (fs : List F) (ds : List D) (A : P → F → R) (Bv : B → F → R)
    (c : F → R) (shift : F → D → F) (phase : D → R)
    (hp : ∀ x, (ds.map (shift x)).Perm fs)
    (hc : ∀ x d, c x * z.bar (c (shift x d)) = phase d)
    (main : R) (row : P → R) (col : B → R) :
    energy z ps bs (center ps bs (fun p b => kernel fs A Bv c p b + main + row p + col b)) =
      sigma ds (fun d => lag fs (gram z ps (demean ps A))
        (gram z bs (demean bs Bv)) shift d * phase d) := by
  rw [center_cancel, center_kernel]
  exact gram_by_lag z ps bs fs ds _ _ c shift phase hp hc

/-- Explicit integer specialization of the Frobenius-square identity. -/
def trivialConj (R : Type) [Lean.Grind.CommRing R] : Conj R where
  bar := id
  zero := rfl
  add _ _ := rfl
  mul _ _ := rfl

theorem integer_gram (ps : List P) (bs : List B) (fs : List F)
    (A : P → F → Int) (Bv : B → F → Int) (c : F → Int) :
    sigma ps (fun p => sigma bs (fun b => (kernel fs A Bv c p b)^2)) =
      paired (trivialConj Int) fs (gram (trivialConj Int) ps A)
        (gram (trivialConj Int) bs Bv) c := by
  rw [← gram_identity]
  unfold energy trivialConj
  apply sum_congr
  intro p
  apply sum_congr
  intro b
  change (kernel fs A Bv c p b)^2 = kernel fs A Bv c p b * kernel fs A Bv c p b
  grind

theorem sum_on (xs : List I) (f g : I → R) (h : ∀ i ∈ xs, f i = g i) :
    sigma xs f = sigma xs g := by
  induction xs with
  | nil => rfl
  | cons i xs ih =>
    rw [sigma, sigma, h i (.head xs), ih (fun j hj => h j (.tail i hj))]

theorem pick [DecidableEq D] (ds : List D) (hd : ds.Nodup) (d : D) (v : D → R) :
    sigma ds (fun e => if d = e then v e else 0) = if d ∈ ds then v d else 0 := by
  induction ds with
  | nil => simp [sigma]
  | cons a ds ih =>
    obtain ⟨hn,ht⟩ := List.nodup_cons.mp hd
    by_cases he : d = a
    · subst d
      simp only [sigma, ih ht, List.mem_cons, hn, ite_true, ite_false, or_false]
      grind
    · simp only [sigma, ih ht, List.mem_cons, he, ite_false, false_or]
      grind

/-- A squared transform sum becomes diagonal under the explicitly
    stated orthogonality law.  No assumption of positivity is needed. -/
theorem orthogonal_energy [DecidableEq D] (z : Conj R) (hs : List I)
    (ds : List D) (hd : ds.Nodup) (v : D → R) (phase : I → D → R) (scale : R)
    (ho : ∀ d ∈ ds, ∀ e ∈ ds, sigma hs (fun h =>
      phase h d * z.bar (phase h e)) = if d = e then scale else 0) :
    sigma hs (fun h => sigma ds (fun d => v d * phase h d) *
      z.bar (sigma ds (fun e => v e * phase h e))) =
    scale * sigma ds (fun d => v d * z.bar (v d)) := by
  have hpt (h : I) :
      sigma ds (fun d => v d * phase h d) * z.bar (sigma ds (fun e => v e * phase h e)) =
      sigma ds (fun d => sigma ds (fun e =>
        (v d * z.bar (v e)) * (phase h d * z.bar (phase h e)))) := by
    rw [bar_sum, ← sum_mul]
    apply sum_congr
    intro d
    rw [← mul_sum]
    apply sum_congr
    intro e
    rw [z.mul]
    grind
  simp only [hpt]
  rw [rotate hs ds ds (fun h d e => (v d * z.bar (v e)) * (phase h d * z.bar (phase h e))),
    ← mul_sum]
  apply sum_on
  intro d hd'
  calc
    _ = sigma ds (fun e => if d = e then scale * (v e * z.bar (v e)) else 0) := by
      apply sum_on
      intro e he
      rw [mul_sum, ho d hd' e he]
      by_cases hde : d = e
      · subst e; simp only [ite_true]; grind
      · simp only [hde, ite_false]; grind
    _ = _ := by rw [pick ds hd d (fun e => scale * (v e * z.bar (v e))), ite_eq_left hd']


def diagonal (fs : List F) (G H : F → F → R) :=
  sigma fs (fun x => G x x * H x x)

/-- Off-diagonal part at one target: all nonzero-lag phases remain.
    ds lists the remaining lags after removing the zero lag d0. -/
theorem gram_residual (z : Conj R) (ps : List P) (bs : List B)
    (fs : List F) (d0 : D) (ds : List D) (A : P → F → R) (Bv : B → F → R)
    (c : F → R) (shift : F → D → F) (phase : D → R)
    (hp : ∀ x, ((d0 :: ds).map (shift x)).Perm fs)
    (hc : ∀ x d, c x * z.bar (c (shift x d)) = phase d)
    (hshift : ∀ x, shift x d0 = x) (hunit : phase d0 = 1) :
    energy z ps bs (kernel fs A Bv c) - diagonal fs (gram z ps A) (gram z bs Bv) =
      sigma ds (fun d => lag fs (gram z ps A) (gram z bs Bv) shift d * phase d) := by
  rw [gram_by_lag z ps bs fs (d0 :: ds) A Bv c shift phase hp hc, sigma, hunit]
  have he : lag fs (gram z ps A) (gram z bs Bv) shift d0 =
      diagonal fs (gram z ps A) (gram z bs Bv) := by
    simp only [lag, diagonal, hshift]
  rw [he]
  grind

/-- Squared deviation from the diagonal term, summed over targets.
    Each nonzero lag is grouped BEFORE the square.  The conclusion
    is not a pointwise estimate, and the phase law and orthogonality
    remain hypotheses.  Apply to demeaned arrays for centered energy. -/
theorem gram_residual_energy [DecidableEq D] (z : Conj R) (ps : List P)
    (bs : List B) (fs : List F) (hs : List I) (d0 : D) (ds : List D)
    (hd : ds.Nodup) (A : P → F → R) (Bv : B → F → R)
    (c : I → F → R) (shift : F → D → F) (phase : I → D → R) (scale : R)
    (hp : ∀ x, ((d0 :: ds).map (shift x)).Perm fs)
    (hc : ∀ h x d, c h x * z.bar (c h (shift x d)) = phase h d)
    (hshift : ∀ x, shift x d0 = x) (hunit : ∀ h, phase h d0 = 1)
    (ho : ∀ d ∈ ds, ∀ e ∈ ds, sigma hs (fun h =>
      phase h d * z.bar (phase h e)) = if d = e then scale else 0) :
    let G := gram z ps A
    let H := gram z bs Bv
    let err := fun h => energy z ps bs (kernel fs A Bv (c h)) - diagonal fs G H
    sigma hs (fun h => err h * z.bar (err h)) =
      scale * sigma ds (fun d => lag fs G H shift d * z.bar (lag fs G H shift d)) := by
  dsimp only
  have hr (h : I) := gram_residual z ps bs fs d0 ds A Bv (c h) shift (phase h)
    hp (hc h) hshift (hunit h)
  simp only [hr]
  exact orthogonal_energy z hs ds hd (lag fs (gram z ps A) (gram z bs Bv) shift)
    phase scale ho

end GramPoint

