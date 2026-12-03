import SelectedCalibration

open Set Filter MeasureTheory
open scoped BigOperators Topology

namespace LearningDynamics

private theorem integrable_unit {X : Type*} [MeasurableSpace X] {μ : Measure X}
    [IsFiniteMeasure μ] {f : X → ℝ} (hm : Measurable f)
    (h₀ : ∀ x, 0 ≤ f x) (h₁ : ∀ x, f x ≤ 1) : Integrable f μ :=
  (integrable_const (1 : ℝ)).mono' hm.aestronglyMeasurable
    (Eventually.of_forall fun x => by rw [Real.norm_eq_abs, abs_of_nonneg (h₀ x)]; exact h₁ x)

/-- Proposition 3.16 (8): both bounds for the accuracy of the average,
starting from calibration of every constituent under the normalized law. -/
theorem calibrated_ensemble_accuracy_exact {X : Type*} [MeasurableSpace X] (ν : Measure X)
    [IsProbabilityMeasure ν] {K C : ℕ} (hK : 0 < K) (hC : 2 ≤ C)
    (p : X → Fin K → Law C) (truth F : X → Fin C)
    (hp : ∀ i a, Measurable (fun x => (p x i).prob a))
    (hT : Measurable truth) (hF : Measurable F)
    (hmax : ∀ x a, (average hK (p x)).prob a ≤ (average hK (p x)).prob (F x))
    (hcal : ∀ i, CalibratedMoments ν (fun x => p x i) truth) :
    let h := (∑ i, ∫ x, entropy (p x i) ∂ν) / (K : ℝ)
    let acc := ν.real {x | F x = truth x}
    (2 * confidenceRate C h - 1 ≤ acc) ∧
      (1 - 2 * Real.log C * h ≤ 2 * confidenceRate C h - 1) := by
  classical
  intro h acc
  have hlog : 0 ≤ Real.log (C : ℝ) :=
    Real.log_nonneg (by exact_mod_cast (show 1 ≤ C by omega))
  have hAtom (a : Fin C) : Measurable (fun x => atom (truth x) a) :=
    (measurable_of_countable (fun z : Fin C => atom z a)).comp hT
  have hAtom₀ (a b : Fin C) : 0 ≤ atom a b := by
    by_cases hz : b = a <;> simp [atom,hz]
  have hAtom₁ (a b : Fin C) : atom a b ≤ 1 := by
    by_cases hz : b = a <;> simp [atom,hz]
  have hEntropy (i : Fin K) : Measurable (fun x => entropy (p x i)) := by
    unfold entropy entropyRaw
    exact (Finset.measurable_sum _ fun a _ => Real.continuous_negMulLog.measurable.comp (hp i a)).div_const _
  have hE (i : Fin K) : Integrable (fun x => entropy (p x i)) ν :=
    integrable_unit (hEntropy i) (fun x => entropy_nonneg hC (p x i))
      (fun x => entropy_le_one hC (p x i))
  have hG (i : Fin K) : Integrable (fun x => confidenceRate C (entropy (p x i))) ν :=
    integrable_unit (by unfold confidenceRate; exact (measurable_const.mul (hEntropy i)).exp)
      (fun _ => (Real.exp_pos _).le)
      (fun x => Real.exp_le_one_iff.mpr <| mul_nonpos_of_nonpos_of_nonneg
        (neg_nonpos.mpr hlog) (entropy_nonneg hC (p x i)))
  have hProduct (i : Fin K) (a : Fin C) :
      Integrable (fun x => (p x i).prob a * (p x i).prob a) ν :=
    integrable_unit ((hp i a).mul (hp i a)) (fun _ => mul_self_nonneg _)
      (fun x => mul_le_one₀ ((p x i).le_one a) ((p x i).nonneg a) ((p x i).le_one a))
  have hK₂ (i : Fin K) : Integrable (fun x => ∑ a, (p x i).prob a * (p x i).prob a) ν :=
    integrable_finset_sum _ (fun a _ => hProduct i a)
  have hCross (i : Fin K) (a : Fin C) :
      Integrable (fun x => (p x i).prob a * atom (truth x) a) ν :=
    integrable_unit ((hp i a).mul (hAtom a))
      (fun x => mul_nonneg ((p x i).nonneg a) (hAtom₀ _ _))
      (fun x => mul_le_one₀ ((p x i).le_one a) (hAtom₀ _ _) (hAtom₁ _ _))
  have hTruth (i : Fin K) : Integrable (fun x => (p x i).prob (truth x)) ν := by
    have he (x : X) : (p x i).prob (truth x) = ∑ a, (p x i).prob a * atom (truth x) a := by
      simp [atom,mul_ite]
    simp_rw [he]
    exact integrable_finset_sum _ (fun a _ => hCross i a)
  let D : Set X := {x | F x = truth x}
  have hD : MeasurableSet D := measurableSet_eq_fun_of_countable hF hT
  have hInd : (fun x => correct (F x) (truth x)) = D.indicator (fun _ => (1 : ℝ)) := by
    funext x
    by_cases hx : F x = truth x <;> simp [D, correct, Set.indicator, hx]
  have hCorrect : Integrable (fun x => correct (F x) (truth x)) ν := by
    rw [hInd]
    exact (integrable_const _).indicator hD
  have hInt : (∫ x, correct (F x) (truth x) ∂ν) = acc := by
    rw [hInd, integral_indicator_const 1 hD]
    simp [acc,D]
  have hb := ensemble_jensen_accuracy ν hK hC p truth F hmax hE hG hK₂ hTruth hCorrect
    (fun i => calibration_collision_identity ν _ truth (hcal i) (hp i) (hCross i) (hProduct i))
  have hl : 1 - 2 * Real.log (C : ℝ) * h ≤ 2 * confidenceRate C h - 1 := by
    have hh := Real.add_one_le_exp (-Real.log (C : ℝ) * h)
    unfold confidenceRate
    linarith
  exact ⟨by simpa only [h, hInt] using hb, hl⟩

/-- Final assertion of Proposition 3.16, also when ensemble sizes vary. -/
theorem calibrated_ensemble_accuracy_tendsto_one {C : ℕ} (h acc : ℕ → ℝ)
    (ht : Tendsto h atTop (𝓝 0))
    (hlo : ∀ k, 1 - 2 * Real.log C * h k ≤ acc k) (hhi : ∀ k, acc k ≤ 1) :
    Tendsto acc atTop (𝓝 1) := by
  have hb := (tendsto_const_nhds (x := (1 : ℝ))).sub
    ((tendsto_const_nhds (x := 2 * Real.log (C : ℝ))).mul ht)
  simp only [mul_zero, sub_zero] at hb
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le hb tendsto_const_nhds hlo hhi

end LearningDynamics

#print axioms LearningDynamics.calibrated_ensemble_accuracy_exact
#print axioms LearningDynamics.calibrated_ensemble_accuracy_tendsto_one
