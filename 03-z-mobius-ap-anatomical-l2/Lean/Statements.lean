import Mathlib

set_option autoImplicit false
set_option relaxedAutoImplicit false

noncomputable section

-- @@ L-goldbach-asm-gcd-split-l2-mobius
theorem AsmGcdSplitL2Mobius :
  (by
  classical
  exact (
∀ (Q1 Q2 N m : Nat), 1 ≤ Q1 → 1 ≤ m →
  (Finset.sum ((Finset.Icc Q1 Q2).filter (fun q => Nat.gcd q N = 1 ∧ q ∣ m))
    (fun q => (ArithmeticFunction.moebius q : Int))) ^ 2 =
  Finset.sum ((Finset.Icc 1 Q2).filter (fun g => Nat.gcd g N = 1 ∧ g ∣ m))
    (fun g => ((ArithmeticFunction.moebius g : Int) ^ 2) *
      Finset.sum ((Finset.Icc 1 (Q2 / g)).filter
        (fun s1 => Q1 ≤ g * s1 ∧ g * s1 ≤ Q2 ∧ Nat.gcd s1 (g * N) = 1 ∧ g * s1 ∣ m))
        (fun s1 => Finset.sum ((Finset.Icc 1 (Q2 / g)).filter
          (fun s2 => Q1 ≤ g * s2 ∧ g * s2 ≤ Q2 ∧ Nat.gcd s2 (g * N) = 1 ∧ Nat.gcd s1 s2 = 1 ∧ g * s1 * s2 ∣ m))
          (fun s2 => (ArithmeticFunction.moebius s1 : Int) * (ArithmeticFunction.moebius s2 : Int))))
)) := by
  sorry

-- @@ L-goldbach-asm-selberg-qd-square-divisors
theorem AsmSelbergQdSquareDivisors :
  (by
  classical
  exact (
∀ (D N L : Nat), 1 ≤ D → 1 ≤ N → 1 ≤ L →
  let G : Real := Finset.sum ((Finset.Icc 1 D).filter (fun e => Nat.gcd e N = 1))
    (fun e => ((ArithmeticFunction.moebius e : Real) ^ 2) / (Nat.totient e : Real));
  let lam : Nat → Real := fun d =>
    if Nat.gcd d N = 1 then
      ((ArithmeticFunction.moebius d : Real) * (d : Real)) / ((Nat.totient d : Real) * G) *
        Finset.sum ((Finset.Icc 1 (D / d)).filter (fun r => Nat.gcd r (d * N) = 1))
          (fun r => ((ArithmeticFunction.moebius r : Real) ^ 2) / (Nat.totient r : Real))
    else 0;
  let QD : Real := Finset.sum (Finset.Icc 1 D) (fun d1 =>
    Finset.sum (Finset.Icc 1 D) (fun d2 =>
      if Nat.gcd (Nat.lcm d1 d2) (L * N) = 1 then
        (lam d1 * lam d2) / (Nat.lcm d1 d2 : Real)
      else 0));
  (QD = (G ^ 2)⁻¹ * Finset.sum ((Finset.Icc 1 D).filter (fun e => Nat.gcd e (L * N) = 1))
    (fun e => (((ArithmeticFunction.moebius e : Real) ^ 2) / (Nat.totient e : Real)) *
      (Finset.sum ((Finset.Icc 1 (D / e)).filter (fun u => u ∣ L ∧ Nat.gcd u (e * N) = 1))
        (fun u => ((ArithmeticFunction.moebius u : Real) ^ 2) / (Nat.totient u : Real))) ^ 2)) ∧
  (QD ≤ G⁻¹ * ((L : Real) / (Nat.totient L : Real)) ^ 2)
)) := by
  sorry

-- @@ L-goldbach-asm-alpha-rankin-balance
theorem AsmAlphaRankinBalance :
  (by
  classical
  exact (
let f1 : Real → Real := fun a => 2 - a + a * Real.log (a / 2);
let f2 : Real → Real := fun a => (a * Real.log a - a + 1) / 2;
∃ aStar : Real,
  aStar ∈ Set.Ioo (1 : Real) 2 ∧
  f1 aStar = f2 aStar ∧
  (∀ a : Real, a ∈ Set.Icc (1 : Real) 2 → min (f1 a) (f2 a) ≤ min (f1 aStar) (f2 aStar)) ∧
  (∀ a : Real, a ∈ Set.Ioo (1 : Real) 2 → f1 a = f2 a → a = aStar) ∧
  (152961 : Real) / 100000 < aStar ∧ aStar < (152962 : Real) / 100000 ∧
  (6024 : Real) / 100000 < min (f1 aStar) (f2 aStar) ∧
  min (f1 aStar) (f2 aStar) < (6025 : Real) / 100000
)) := by
  sorry

-- @@ L-goldbach-asm-tau3-lcm-euler-bound
theorem AsmTau3LcmEulerBound :
  (by
  classical
  exact (
∀ (K : Nat), 1 ≤ K →
  let lhs : Real := Finset.sum (Finset.Icc 1 K) (fun k1 =>
    Finset.sum (Finset.Icc 1 K) (fun k2 =>
      (((ArithmeticFunction.moebius k1 : Real) ^ 2) *
        ((ArithmeticFunction.moebius k2 : Real) ^ 2) *
        ((3 : Real) ^ (Nat.lcm k1 k2).primeFactors.card)) /
      ((Nat.lcm k1 k2 : Real) * (Nat.totient k1 : Real) * (Nat.totient k2 : Real))));
  let ep : Real := Finset.prod ((Finset.Icc 1 K).filter Nat.Prime) (fun p =>
    1 + 6 / ((p : Real) * ((p : Real) - 1)) +
        3 / ((p : Real) * (((p : Real) - 1) ^ 2)));
  lhs ≤ ep ∧ ep ≤ (24 : Real)
)) := by
  sorry

-- @@ L-goldbach-asm-omega-rankin-tails
theorem AsmOmegaRankinTails :
  (by
  classical
  exact (
∀ (S : Finset Nat) (n : Nat) (a L : Real),
  1 < a → a < 2 →
  ((if a * L < (n.primeFactors.card : Real) then (1 : Real) else 0) ≤
    Real.rpow a ((n.primeFactors.card : Real) - a * L)) ∧
  (((S.filter (fun m => a * L < (m.primeFactors.card : Real))).card : Real) ≤
    Real.rpow a (-a * L) * Finset.sum S (fun m => a ^ m.primeFactors.card)) ∧
  ((if (n.primeFactors.card : Real) ≤ a * L then (1 : Real) else 0) ≤
    Real.rpow (a / 2) ((n.primeFactors.card : Real) - a * L))
)) := by
  sorry
