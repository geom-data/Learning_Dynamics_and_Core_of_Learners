import LearningDynamics

open Set Filter MeasureTheory
open scoped ENNReal BigOperators

namespace LearningDynamics

/-- Proposition 2.9 on the normalized selected domain: the exact accuracy
identity, Jensen bound, and entropy-core specialization. -/
theorem calibrated_selected_accuracy {X : Type*} [MeasurableSpace X] (μ : Measure X)
    [IsProbabilityMeasure μ] {n : ℕ} (hn : 2 ≤ n)
    (p : X → Law n) (truth : X → Fin n) (pick : Law n → Fin n)
    (hmax : ∀ x i, (p x).prob i ≤ (p x).prob (pick (p x)))
    (hcal : CalibratedMoments μ p truth)
    (hpick : ∀ a, Measurable (fun x => atom (pick (p x)) a))
    (hT : ∀ a, Integrable (fun x => atom (pick (p x)) a * atom (truth x) a) μ)
    (hP : ∀ a, Integrable (fun x => atom (pick (p x)) a * (p x).prob a) μ)
    (he : Integrable (fun x => entropy (p x)) μ)
    (hc : Integrable (fun x => (p x).prob (pick (p x))) μ)
    (hf : Integrable (fun x => confidenceRate n (entropy (p x))) μ) :
    let acc := ∫ x, correct (pick (p x)) (truth x) ∂μ
    acc = (∫ x, (p x).prob (pick (p x)) ∂μ) ∧
      confidenceRate n (∫ x, entropy (p x) ∂μ) ≤ acc ∧
      ∀ h : ℝ, (∀ᵐ x ∂μ, entropy (p x) ≤ h) → confidenceRate n h ≤ acc := by
  intro acc
  have hJ := calibrated_core_accuracy μ hn p truth pick hmax hcal hpick hT hP he hc hf
  refine ⟨calibration_accuracy_identity μ p truth pick hcal hpick hT hP, hJ, ?_⟩
  intro h hh
  have hle : (∫ x, entropy (p x) ∂μ) ≤ h := by
    simpa using integral_mono_ae he (integrable_const h) hh
  have hlog : 0 ≤ Real.log (n : ℝ) :=
    Real.log_nonneg (by exact_mod_cast (show 1 ≤ n by omega))
  exact (Real.exp_le_exp.mpr (mul_le_mul_of_nonpos_left hle (neg_nonpos.mpr hlog))).trans hJ

/-- An acceptance set determined by the prediction can be absorbed into
the bounded calibration test. -/
theorem CalibratedMoments.restrict_prediction {X : Type*} [MeasurableSpace X] {n : ℕ}
    {μ : Measure X} {p : X → Law n} {truth : X → Fin n}
    (hcal : CalibratedMoments μ p truth) (B : Set (Law n))
    (hB : MeasurableSet (p ⁻¹' B)) :
    CalibratedMoments (μ.restrict (p ⁻¹' B)) p truth := by
  classical
  intro a g hg hb
  let A := p ⁻¹' B
  let g' (q : Law n) := B.indicator g q
  have hg' : (fun x => g' (p x)) = A.indicator (fun x => g (p x)) := by
    funext x
    by_cases hx : p x ∈ B <;> simp [g', A, Set.indicator, hx]
  have hbound (q : Law n) : |g' q| ≤ 1 := by
    by_cases hq : q ∈ B <;> simp [g', Set.indicator, hq, hb]
  have h := hcal a g' (hg'.symm ▸ hg.indicator hB) hbound
  rw [← integral_indicator hB, ← integral_indicator hB]
  convert h using 2 <;> funext x <;>
    by_cases hx : p x ∈ B <;> simp [g', Set.indicator, hx]

theorem CalibratedMoments.scale_measure {X : Type*} [MeasurableSpace X] {n : ℕ}
    {μ : Measure X} {p : X → Law n} {truth : X → Fin n}
    (hcal : CalibratedMoments μ p truth) (c : ℝ≥0∞) :
    CalibratedMoments (c • μ) p truth := by
  intro a g hg hb
  simp only [integral_smul_measure, hcal a g hg hb]

private theorem integrable_01 {X : Type*} [MeasurableSpace X] {ν : Measure X}
    [IsFiniteMeasure ν] {f : X → ℝ} (hm : Measurable f)
    (h₀ : ∀ x, 0 ≤ f x) (h₁ : ∀ x, f x ≤ 1) : Integrable f ν :=
  (integrable_const (1 : ℝ)).mono' hm.aestronglyMeasurable
    (Eventually.of_forall fun x => by rw [Real.norm_eq_abs, abs_of_nonneg (h₀ x)]; exact h₁ x)

/-- Proposition 2.9 with calibration on the original domain and selection
by the predictive law. The accuracy and entropy are divided by the selection mass. -/
theorem calibrated_prediction_core {X : Type*} [MeasurableSpace X] (μ : Measure X)
    [IsProbabilityMeasure μ] {n : ℕ} (hn : 2 ≤ n)
    (p : X → Law n) (truth : X → Fin n) (pick : Law n → Fin n)
    (hmax : ∀ x i, (p x).prob i ≤ (p x).prob (pick (p x)))
    (hcal : CalibratedMoments μ p truth)
    (hp : ∀ a, Measurable (fun x => (p x).prob a))
    (htruth : ∀ a, Measurable (fun x => atom (truth x) a))
    (hpick : ∀ a, Measurable (fun x => atom (pick (p x)) a))
    (B : Set (Law n)) (hB : MeasurableSet (p ⁻¹' B)) (hB₀ : μ (p ⁻¹' B) ≠ 0) :
    let A := p ⁻¹' B
    let acc := (∫ x in A, correct (pick (p x)) (truth x) ∂μ) / μ.real A
    acc = (∫ x in A, (p x).prob (pick (p x)) ∂μ) / μ.real A ∧
      confidenceRate n ((∫ x in A, entropy (p x) ∂μ) / μ.real A) ≤ acc ∧
      ∀ h : ℝ, (∀ᵐ x ∂μ.restrict A, entropy (p x) ≤ h) → confidenceRate n h ≤ acc := by
  classical
  intro A acc
  let ν := (μ A)⁻¹ • μ.restrict A
  letI : IsProbabilityMeasure ν := ⟨by
    rw [show ν = (μ A)⁻¹ • μ.restrict A from rfl, Measure.smul_apply, Measure.restrict_apply_univ]
    exact ENNReal.inv_mul_cancel hB₀ (measure_ne_top μ A)⟩
  have hscaled : CalibratedMoments ν p truth :=
    (hcal.restrict_prediction B hB).scale_measure (μ A)⁻¹
  have hAtom₀ (a b : Fin n) : 0 ≤ atom a b := by
    by_cases h : b = a <;> simp [atom,h]
  have hAtom₁ (a b : Fin n) : atom a b ≤ 1 := by
    by_cases h : b = a <;> simp [atom,h]
  have hT (a : Fin n) : Integrable (fun x => atom (pick (p x)) a * atom (truth x) a) ν :=
    integrable_01 ((hpick a).mul (htruth a)) (fun _ => mul_nonneg (hAtom₀ ..) (hAtom₀ ..))
      (fun _ => mul_le_one₀ (hAtom₁ ..) (hAtom₀ ..) (hAtom₁ ..))
  have hP (a : Fin n) : Integrable (fun x => atom (pick (p x)) a * (p x).prob a) ν :=
    integrable_01 ((hpick a).mul (hp a)) (fun x => mul_nonneg (hAtom₀ ..) ((p x).nonneg a))
      (fun x => mul_le_one₀ (hAtom₁ ..) ((p x).nonneg a) ((p x).le_one a))
  have hmE : Measurable (fun x => entropy (p x)) := by
    unfold entropy entropyRaw
    exact (Finset.measurable_sum _ fun i _ => Real.continuous_negMulLog.measurable.comp (hp i)).div_const _
  have hmC : Measurable (fun x => (p x).prob (pick (p x))) := by
    have h (x : X) : (p x).prob (pick (p x)) =
        ∑ i, atom (pick (p x)) i * (p x).prob i := by simp [atom, ite_mul]
    simp_rw [h]
    exact Finset.measurable_sum _ (fun i _ => (hpick i).mul (hp i))
  have he := integrable_01 (ν := ν) hmE
    (fun x => entropy_nonneg hn (p x)) (fun x => entropy_le_one hn (p x))
  have hc := integrable_01 (ν := ν) hmC
    (fun x => (p x).nonneg _) (fun x => (p x).le_one _)
  have hf : Integrable (fun x => confidenceRate n (entropy (p x))) ν :=
    integrable_01 (by unfold confidenceRate; exact ((measurable_const.mul hmE).exp))
      (fun _ => (Real.exp_pos _).le)
      (fun x => Real.exp_le_one_iff.mpr (mul_nonpos_of_nonpos_of_nonneg
        (neg_nonpos.mpr (Real.log_nonneg (by exact_mod_cast (show 1 ≤ n by omega))))
        (entropy_nonneg hn (p x))))
  have h := calibrated_selected_accuracy ν hn p truth pick hmax hscaled hpick hT hP he hc hf
  have hnorm (f : X → ℝ) : (∫ x, f x ∂ν) = (∫ x in A, f x ∂μ) / μ.real A := by
    rw [show ν = (μ A)⁻¹ • μ.restrict A from rfl, integral_smul_measure, ENNReal.toReal_inv,
      smul_eq_mul, ← div_eq_inv_mul, measureReal_def]
  refine ⟨?_, ?_, ?_⟩
  · simpa only [hnorm, acc] using h.1
  · simpa only [hnorm, acc] using h.2.1
  · intro t ht
    simpa only [hnorm, acc] using h.2.2 t (Measure.ae_smul_measure ht (μ A)⁻¹)

end LearningDynamics

#print axioms LearningDynamics.calibrated_selected_accuracy

#print axioms LearningDynamics.CalibratedMoments.restrict_prediction
#print axioms LearningDynamics.calibrated_prediction_core
