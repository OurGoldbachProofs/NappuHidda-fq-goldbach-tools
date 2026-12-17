import Init

/-!
Signed exponent arithmetic for a rectangular truncation.  All subtractions
use Int. No rank, transform, or cancellation estimate is asserted here.
-/
namespace RectangleBudget

def Box (k d b : Int) : Prop :=
  0 < k ∧ 128*k ≤ d ∧ 128*k ≤ b ∧ d+b ≤ 296*k

def n (k : Int) := 400*k
def m (k d b : Int) := n k - d - b
def r (k : Int) := 182*k

def Window (k e c : Int) : Prop :=
  0 ≤ e ∧ e ≤ r k ∧ e ≤ c ∧ c ≤ n k - r k

def pos (x : Int) := max x 0

def regular (k d b e c : Int) :=
  n k + m k d b - 2*e - pos (c-d) - pos (c-b)

def exceptional (k d b e c : Int) :=
  n k + m k d b + 2*d - 2*e - c - pos (c-b)

def j (e c : Int) := c-e

def rOp (k e c : Int) := 2 * (n k - e - c)

def gap (k e c : Int) := 2 * (e+c-382*k)

theorem window_iff (k e c : Int) :
    Window k e c ↔ 0 ≤ e ∧ e ≤ 182*k ∧ e ≤ c ∧ c ≤ 218*k := by
  unfold Window n r
  omega

theorem box_bounds {k d b : Int} (h : Box k d b) :
    d ≤ 168*k ∧ b ≤ 168*k ∧ 104*k ≤ m k d b := by
  unfold Box at h
  unfold m n
  omega

theorem regular_max (k d b e c : Int) :
    regular k d b e c = 800*k - 2*e - max d c - max b c := by
  unfold regular m n pos
  omega

theorem below_cut {k d b e c : Int} (h : Box k d b) (w : Window k e c)
    (hs : e+c ≤ 382*k) :
    36*k ≤ regular k d b e c := by
  rw [regular_max]
  rw [window_iff] at w
  unfold Box at h
  omega

theorem upper_wedge {k e c : Int} (w : Window k e c) (hs : 382*k < e+c) :
    164*k < e ∧ 200*k < c ∧ 18*k < j e c ∧ j e c < 54*k ∧
    0 ≤ rOp k e c ∧ rOp k e c < 36*k := by
  rw [window_iff] at w
  unfold j rOp n
  omega

theorem wedge_identity {k d b e c : Int} (h : Box k d b) (w : Window k e c)
    (hs : 382*k < e+c) :
    regular k d b e c = rOp k e c ∧ rOp k e c + gap k e c = 36*k := by
  have hb := box_bounds h
  have hw := upper_wedge w hs
  have hk := h.1
  rw [regular_max]
  unfold rOp gap n
  omega

/-- Necessary and sufficient arithmetic cut for the unmodified budget. -/
theorem cut_iff {k d b e c : Int} (h : Box k d b) (w : Window k e c) :
    36*k ≤ regular k d b e c ↔ e+c ≤ 382*k := by
  constructor
  · intro hr
    by_cases hh : 382*k < e+c
    · have hid := (wedge_identity h w hh).1
      have hw := upper_wedge w hh
      omega
    · omega
  · exact below_cut h w

theorem exceptional_both {k d b e c : Int} (h : Box k d b) (w : Window k e c) :
    d ≤ exceptional k d b e c ∧ b ≤ exceptional k b d e c := by
  unfold Box at h
  rw [window_iff] at w
  unfold exceptional m n pos
  omega

/-- True for every a ≥ 0, hence also for the layers 0 ≤ a ≤ e. -/
theorem nonunit (c d a : Int) (ha : 0 ≤ a) :
    c-a + pos (d-c+a) - d = pos (c-a-d) ∧ pos (c-a-d) ≤ pos (c-d) := by
  unfold pos
  omega

theorem gap_bounds {k d b e c : Int} (h : Box k d b) (w : Window k e c)
    (hs : 382*k < e+c) :
    0 < gap k e c ∧ gap k e c ≤ 36*k ∧ gap k e c ≤ j e c ∧
    gap k e c + 14*k ≤ min (c-d) (c-b) := by
  unfold Box at h
  rw [window_iff] at w
  unfold gap j
  omega


/-- Arithmetic with two effective conductors c-a and c-u and with the
    same term -2e. Its applicability to a kernel is a separate question. -/
def layered (k d b e c a u : Int) :=
  n k + m k d b - 2*e - pos (c-a-d) - pos (c-u-b)

theorem layered_dominates (k d b e c a u : Int) (ha : 0 ≤ a) (hu : 0 ≤ u) :
    regular k d b e c ≤ layered k d b e c a u := by
  have hd := (nonunit c d a ha).2
  have hb := (nonunit c b u hu).2
  unfold layered regular
  omega

theorem layer_gain (c d a : Int) (ha : 0 ≤ a) :
    pos (c-d) - pos (c-a-d) = min a (pos (c-d)) := by
  unfold pos
  omega

theorem two_gains (k d b e c a u : Int) (ha : 0 ≤ a) (hu : 0 ≤ u) :
    layered k d b e c a u =
      regular k d b e c + min a (pos (c-d)) + min u (pos (c-b)) := by
  rw [← layer_gain c d a ha, ← layer_gain c b u hu]
  unfold regular layered
  omega

/-- The remaining positive deficit is exact throughout the rectangle. -/
theorem deficit {k d b e c a u : Int} (h : Box k d b) (w : Window k e c)
    (ha : 0 ≤ a) (hu : 0 ≤ u) :
    pos (36*k - layered k d b e c a u) = pos (gap k e c - a - u) := by
  by_cases hs : 382*k < e+c
  · have hi := wedge_identity h w hs
    have hg := gap_bounds h w hs
    have hk := h.1
    rw [two_gains k d b e c a u ha hu]
    unfold pos
    omega
  · have hr := below_cut h w (by omega)
    have hl := layered_dominates k d b e c a u ha hu
    unfold pos gap
    omega

theorem layered_iff {k d b e c a u : Int} (h : Box k d b) (w : Window k e c)
    (ha : 0 ≤ a) (hu : 0 ≤ u) :
    36*k ≤ layered k d b e c a u ↔ gap k e c ≤ a+u := by
  have hf := deficit h w ha hu
  unfold pos at hf
  omega

theorem unresolved_wedge {k d b e c a u : Int} (h : Box k d b) (w : Window k e c)
    (ha : 0 ≤ a) (hu : 0 ≤ u) (hl : layered k d b e c a u < 36*k) :
    382*k < e+c ∧ a+u < gap k e c ∧ a+u < j e c ∧
    36*k - layered k d b e c a u = gap k e c - a - u := by
  have hf := deficit h w ha hu
  unfold pos at hf
  have hg : a+u < gap k e c := by omega
  have hs : 382*k < e+c := by unfold gap at hg; omega
  have ht := gap_bounds h w hs
  omega

/-- The extreme boundary gives zero unmodified saving, so the sign
    in upper_wedge cannot generally be strengthened to strict positivity. -/
theorem zero_corner (k : Int) (hk : 0 < k) :
    Box k (148*k) (148*k) ∧ Window k (182*k) (218*k) ∧
    regular k (148*k) (148*k) (182*k) (218*k) = 0 ∧
    gap k (182*k) (218*k) = 36*k ∧ j (182*k) (218*k) = 36*k := by
  rw [window_iff]
  unfold Box regular m n pos gap j
  omega

end RectangleBudget

