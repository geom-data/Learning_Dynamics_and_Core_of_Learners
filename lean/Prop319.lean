import LearningDynamics
import SharpDKW
import Mathlib.Analysis.PSeries

open Set MeasureTheory ProbabilityTheory Filter
open scoped ENNReal BigOperators Topology

namespace LearningDynamicsProp319

noncomputable section

open Classical

open LearningDynamics LearningDynamicsDKW

variable {Z Ω : Type*} [MeasurableSpace Z]

/-- Population coverage of a JS core at the given threshold. -/
def coverage (ν : Measure Z) (j : Z → ℝ) (t : ℝ) : ℝ :=
  ν.real (jsCore j t)

/-- Population mass of incorrect predictions in that core. -/
def errorMass (ν : Measure Z) (j : Z → ℝ) (wrong : Set Z) (t : ℝ) : ℝ :=
  ν.real (jsCore j t ∩ wrong)

/-- Empirical mass: the count in the sublevel set divided by the sample size. -/
def empirical {n : ℕ} (Y : Fin n → Z) (j : Z → ℝ) (t : ℝ) : ℝ :=
  empiricalCDF (fun i => j (Y i)) t

private theorem cdf_eq_coverage (ν : Measure Z) [IsProbabilityMeasure ν]
    (j : Z → ℝ) (hj : Measurable j) (t : ℝ) :
    cdf (ν.map j) t = coverage ν j t := by
  haveI := Measure.isProbabilityMeasure_map hj.aemeasurable (μ := ν)
  rw [cdf_eq_real, measureReal_def, Measure.map_apply hj measurableSet_Iic]; rfl

private theorem masked_cdf_eq_errorMass (ν : Measure Z) [IsProbabilityMeasure ν]
    (j : Z → ℝ) (hj : Measurable j) (wrong : Set Z) (hw : MeasurableSet wrong)
    {t : ℝ} (ht : t ≤ 1) :
    cdf (ν.map (LearningDynamicsDKW.maskedScore j wrong)) t = errorMass ν j wrong t := by
  rw [cdf_eq_coverage ν _ (maskedScore_measurable hj hw), coverage, jsCore,
    maskedScore_sublevel j wrong ht]; rfl

private theorem errorMass_bounds (ν : Measure Z) [IsProbabilityMeasure ν]
    (j : Z → ℝ) (wrong : Set Z) (t : ℝ) :
    0 ≤ errorMass ν j wrong t ∧ errorMass ν j wrong t ≤ coverage ν j t :=
  ⟨measureReal_nonneg, measureReal_mono inter_subset_left⟩

omit [MeasurableSpace Z] in
/-- The empirical analogue of the mask identity: this is exactly the count
of erroneous samples in the core divided by the sample size. -/
theorem empirical_error_count {n : ℕ} (Y : Fin n → Z)
    (j : Z → ℝ) (wrong : Set Z) {t : ℝ} (ht : t ≤ 1) :
    empirical Y (LearningDynamicsDKW.maskedScore j wrong) t =
      ((Finset.univ.filter fun i => j (Y i) ≤ t ∧ Y i ∈ wrong).card : ℝ) / n := by
  classical
  unfold empirical empiricalCDF countLE
  have h : (Finset.univ.filter fun i => LearningDynamicsDKW.maskedScore j wrong (Y i) ≤ t) =
      (Finset.univ.filter fun i => j (Y i) ≤ t ∧ Y i ∈ wrong) := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    change Y i ∈ {x | LearningDynamicsDKW.maskedScore j wrong x ≤ t} ↔ _
    rw [maskedScore_sublevel j wrong ht]; rfl
  rw [h]

/-- The paper's simultaneous DKW radius. -/
def radius (n : ℕ) (δ : ℝ) : ℝ := Real.sqrt (Real.log (4 / δ) / (2 * n))

/-- The good event records precisely the two empirical deviations of the preprint. -/
def good {n : ℕ} (ν : Measure Z) (X : Fin n → Ω → Z)
    (j : Z → ℝ) (wrong : Set Z) (ε : ℝ) : Set Ω :=
  {ω | ∀ t ∈ Icc (0 : ℝ) 1,
    |empirical (fun i => X i ω) j t - coverage ν j t| ≤ ε ∧
    |empirical (fun i => X i ω) (LearningDynamicsDKW.maskedScore j wrong) t -
      errorMass ν j wrong t| ≤ ε}

/-- A single failure event suffices for all thresholds, without assuming
independence between the ordinary and error-masked scores. -/
theorem finite_sample_good [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (ν : Measure Z) [IsProbabilityMeasure ν] {n : ℕ} (hn : 0 < n)
    (X : Fin n → Ω → Z) (hm : ∀ i, Measurable (X i))
    (hi : iIndepFun X μ) (hl : ∀ i, μ.map (X i) = ν)
    (j : Z → ℝ) (hj : Measurable j) (wrong : Set Z) (hw : MeasurableSet wrong)
    {δ : ℝ} (hd0 : 0 < δ) (hd1 : δ < 1) :
    μ (good ν X j wrong (radius n δ))ᶜ ≤ ENNReal.ofReal δ := by
  have hdkw := joint_score_dkw μ ν hn X hm hi hl j
    (LearningDynamicsDKW.maskedScore j wrong) hj (maskedScore_measurable hj hw) hd0 hd1
  dsimp only at hdkw
  apply le_trans (measure_mono ?_) hdkw
  intro ω hω
  by_contra h
  apply hω
  intro t ht
  constructor
  · apply le_of_not_gt
    intro ht'
    apply h
    apply Or.inl
    refine ⟨t, ?_⟩
    rwa [cdf_eq_coverage ν j hj]
  · apply le_of_not_gt
    intro ht'
    apply h
    apply Or.inr
    refine ⟨t, ?_⟩
    rwa [masked_cdf_eq_errorMass ν j hj wrong hw ht.2]

/-- Supremum over eligible cuts; the empty supremum is defined to be zero. -/
def uniformError {n : ℕ} (ν : Measure Z) (Y : Fin n → Z)
    (j : Z → ℝ) (wrong : Set Z) (κ : ℝ) : ℝ :=
  sSup (insert 0 {e | ∃ t ∈ Icc (0 : ℝ) 1, κ ≤ empirical Y j t ∧
    e = |coreAccuracy (coverage ν j t) (errorMass ν j wrong t) -
      coreAccuracy (empirical Y j t)
        (empirical Y (LearningDynamicsDKW.maskedScore j wrong) t)|})

/-- Equations (9) and (10) hold on the same event for all eligible thresholds,
including a threshold selected after looking at the validation sample. -/
theorem bounds_of_good (ν : Measure Z) [IsProbabilityMeasure ν] {n : ℕ}
    (X : Fin n → Ω → Z) (j : Z → ℝ) (wrong : Set Z) {ε : ℝ}
    (he : 0 ≤ ε) {ω : Ω} (hω : ω ∈ good ν X j wrong ε) :
    (∀ t ∈ Icc (0 : ℝ) 1, ε < empirical (fun i => X i ω) j t →
      0 < coverage ν j t ∧
        coreAccuracy (empirical (fun i => X i ω) j t - ε)
          (empirical (fun i => X i ω) (LearningDynamicsDKW.maskedScore j wrong) t + ε)
          ≤ coreAccuracy (coverage ν j t) (errorMass ν j wrong t)) ∧
    (∀ κ > ε, 0 ≤ uniformError ν (fun i => X i ω) j wrong κ ∧
      uniformError ν (fun i => X i ω) j wrong κ ≤ 2 * ε / κ) := by
  change ∀ t ∈ Icc (0 : ℝ) 1, _ at hω
  have pointCov t (ht : t ∈ Icc (0 : ℝ) 1) (hh : ε < empirical (fun i => X i ω) j t) :
      0 < coverage ν j t := by
    linarith [(abs_le.mp (hω t ht).1).2]
  constructor
  · intro t ht hch
    exact ⟨pointCov t ht hch, empirical_lower_bound (errorMass_bounds ν j wrong t).1 hch
      (by rw [abs_sub_comm]; exact (hω t ht).1)
      (by rw [abs_sub_comm]; exact (hω t ht).2)⟩
  · intro κ hk
    have hb : ∀ e ∈ (insert 0 {e | ∃ t ∈ Icc (0 : ℝ) 1,
        κ ≤ empirical (fun i => X i ω) j t ∧
        e = |coreAccuracy (coverage ν j t) (errorMass ν j wrong t) -
          coreAccuracy (empirical (fun i => X i ω) j t)
            (empirical (fun i => X i ω) (LearningDynamicsDKW.maskedScore j wrong) t)|}), e ≤ 2 * ε / κ := by
      intro e h
      rcases Set.mem_insert_iff.mp h with rfl | ⟨t, ht, hc, rfl⟩
      · exact div_nonneg (mul_nonneg (by norm_num) he) (he.trans hk.le)
      · exact empirical_uniform_error (errorMass_bounds ν j wrong t).1
          (errorMass_bounds ν j wrong t).2 hk hc
          (by rw [abs_sub_comm]; exact (hω t ht).1)
          (by rw [abs_sub_comm]; exact (hω t ht).2)
    exact ⟨le_csSup ⟨_, hb⟩ (mem_insert _ _), csSup_le ⟨0, mem_insert _ _⟩ hb⟩

/-- Proposition 3.19's finite-sample claim on a single measurable event.
Its complement has mass at most δ, and both inequalities hold throughout it. -/
theorem finite_sample_reliability [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (ν : Measure Z) [IsProbabilityMeasure ν] {n : ℕ} (hn : 0 < n)
    (X : Fin n → Ω → Z) (hm : ∀ i, Measurable (X i))
    (hi : iIndepFun X μ) (hl : ∀ i, μ.map (X i) = ν)
    (j : Z → ℝ) (hj : Measurable j) (wrong : Set Z) (hw : MeasurableSet wrong)
    {δ : ℝ} (hd0 : 0 < δ) (hd1 : δ < 1) :
    let ε := radius n δ
    ∃ G : Set Ω, MeasurableSet G ∧ μ Gᶜ ≤ ENNReal.ofReal δ ∧
      ∀ ω ∈ G,
        (∀ t ∈ Icc (0 : ℝ) 1, ε < empirical (fun i => X i ω) j t →
          0 < coverage ν j t ∧
            coreAccuracy (empirical (fun i => X i ω) j t - ε)
              (empirical (fun i => X i ω) (LearningDynamicsDKW.maskedScore j wrong) t + ε)
              ≤ coreAccuracy (coverage ν j t) (errorMass ν j wrong t)) ∧
        (∀ κ > ε, 0 ≤ uniformError ν (fun i => X i ω) j wrong κ ∧
          uniformError ν (fun i => X i ω) j wrong κ ≤ 2 * ε / κ) := by
  let ε := radius n δ
  let z := LearningDynamicsDKW.maskedScore j wrong
  have hz : Measurable z := maskedScore_measurable hj hw
  let A : Set Ω := {ω | ∃ t : ℝ, ε < |empirical (fun i => X i ω) j t - cdf (ν.map j) t|}
  let B : Set Ω := {ω | ∃ t : ℝ, ε < |empirical (fun i => X i ω) z t - cdf (ν.map z) t|}
  have hA : MeasurableSet A :=
    measurableSet_all_real_deviation (fun i => hj.comp (hm i)) _ _
  have hB : MeasurableSet B :=
    measurableSet_all_real_deviation (fun i => hz.comp (hm i)) _ _
  refine ⟨(A ∪ B)ᶜ, (hA.union hB).compl, ?_, ?_⟩
  · simpa only [compl_compl] using joint_score_dkw μ ν hn X hm hi hl j z hj hz hd0 hd1
  · intro ω hω
    refine bounds_of_good ν X j wrong (Real.sqrt_nonneg _) (ω := ω) ?_
    intro t ht
    constructor
    · apply le_of_not_gt
      intro h
      apply hω
      apply Or.inl
      exact ⟨t, by rwa [cdf_eq_coverage ν j hj]⟩
    · apply le_of_not_gt
      intro h
      apply hω
      apply Or.inr
      exact ⟨t, by rwa [masked_cdf_eq_errorMass ν j hj wrong hw ht.2]⟩

/-- The exact schedule used in Proposition 3.19. -/
def failureBudget (n : ℕ) : ℝ := 1 / (n : ℝ)^2

/-- The paper's almost-sure rate. -/
def scale (n : ℕ) : ℝ := Real.sqrt (Real.log n / n)

private theorem scale_tendsto_zero : Tendsto scale atTop (𝓝 0) := by
  have h : Tendsto (fun x : ℝ => Real.log x / x) atTop (𝓝 0) := by
    simpa using Real.tendsto_pow_log_div_mul_add_atTop 1 0 1 one_ne_zero
  have h' := h.comp (tendsto_natCast_atTop_atTop (R := ℝ))
  change Tendsto (fun n : ℕ => Real.sqrt (Real.log (n : ℝ) / (n : ℝ))) atTop (𝓝 0)
  simpa only [Function.comp_def, Real.sqrt_zero] using
    (Real.continuous_sqrt.continuousAt.tendsto.comp h')

private theorem radius_le_two_scale {n : ℕ} (hn : 2 ≤ n) :
    radius n (failureBudget n) ≤ 2 * scale n := by
  have hn' : (2 : ℝ) ≤ n := by exact_mod_cast hn
  have hp : (0 : ℝ) < n := by linarith
  have hl : 0 ≤ Real.log (n : ℝ) := Real.log_nonneg (by linarith)
  have hlog : Real.log 4 ≤ 2 * Real.log (n : ℝ) := by
    have h := Real.log_le_log (by norm_num : (0 : ℝ) < 4)
      (show (4 : ℝ) ≤ (n : ℝ)^2 by nlinarith)
    rwa [Real.log_pow, Nat.cast_two] at h
  have harg : Real.log (4 / failureBudget n) / (2 * (n : ℝ)) ≤
      4 * (Real.log (n : ℝ) / n) := by
    rw [failureBudget, div_div_eq_mul_div, div_one, Real.log_mul (by norm_num) (pow_ne_zero _ hp.ne'),
      Real.log_pow, Nat.cast_two]
    apply (div_le_iff₀ (by positivity : 0 < 2 * (n : ℝ))).2
    field_simp [hp.ne']
    nlinarith
  calc
    radius n (failureBudget n) ≤ Real.sqrt (4 * (Real.log (n : ℝ) / n)) :=
      Real.sqrt_le_sqrt harg
    _ = 2 * scale n := by
      unfold scale
      rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4), show Real.sqrt 4 = 2 by
        rw [show (4 : ℝ) = 2^2 by norm_num, Real.sqrt_sq (by norm_num)]]

/-- The almost-sure clause of Proposition 3.19 for successive prefixes of a single
i.i.d. validation stream, with the manuscript's explicit rate under the supremum. -/
theorem almost_sure_uniform_rate [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (ν : Measure Z) [IsProbabilityMeasure ν] (X : ℕ → Ω → Z)
    (hm : ∀ i, Measurable (X i)) (hi : iIndepFun X μ)
    (hl : ∀ i, μ.map (X i) = ν)
    (j : Z → ℝ) (hj : Measurable j) (wrong : Set Z) (hw : MeasurableSet wrong)
    {κ : ℝ} (hk : 0 < κ) :
    ∀ᵐ ω ∂μ, (fun n => uniformError ν (fun i : Fin n => X i.val ω) j wrong κ)
      =O[atTop] scale := by
  let bad (n : ℕ) := if 2 ≤ n then
    (good ν (fun i : Fin n => X i.val) j wrong (radius n (failureBudget n)))ᶜ else ∅
  have hb n : μ (bad n) ≤ ENNReal.ofReal (failureBudget n) := by
    by_cases hn : 2 ≤ n
    · have hn' : (2 : ℝ) ≤ n := by exact_mod_cast hn
      simp only [bad, if_pos hn]
      exact finite_sample_good μ ν (by omega) (fun i => X i.val)
        (fun i => hm i.val) (iIndepFun.precomp Fin.val_injective hi)
        (fun i => hl i.val) j hj wrong hw
        (by unfold failureBudget; positivity)
        (by unfold failureBudget; apply (div_lt_one (by positivity)).2; nlinarith)
    · simp [bad, hn]
  have hf : Summable failureBudget := Real.summable_one_div_nat_pow.mpr (by norm_num)
  have hs : (∑' n, μ (bad n)) ≠ ∞ :=
    ((ENNReal.tsum_le_tsum hb).trans_lt hf.tsum_ofReal_lt_top).ne
  have hsmall : ∀ᶠ n in atTop, 2 * scale n < κ := by
    have h := (tendsto_const_nhds.mul scale_tendsto_zero : Tendsto (fun n => 2 * scale n) atTop (𝓝 (2 * 0)))
    rw [mul_zero] at h
    exact h.eventually (gt_mem_nhds hk)
  filter_upwards [MeasureTheory.ae_eventually_notMem hs] with ω hω
  refine Asymptotics.isBigO_iff.mpr ⟨4 / κ, ?_⟩
  filter_upwards [hω, hsmall, eventually_ge_atTop (2 : ℕ)] with n hgood hk' hn
  have hg : ω ∈ good ν (fun i : Fin n => X i.val) j wrong (radius n (failureBudget n)) := by
    simpa [bad, hn] using hgood
  have he := radius_le_two_scale hn
  have hbound := (bounds_of_good ν _ j wrong (Real.sqrt_nonneg _) hg).2 κ (he.trans_lt hk')
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hbound.1,
    abs_of_nonneg (show 0 ≤ scale n from Real.sqrt_nonneg _)]
  calc
    _ ≤ 2 * radius n (failureBudget n) / κ := hbound.2
    _ ≤ 2 * (2 * scale n) / κ :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left he (by norm_num)) hk.le
    _ = 4 / κ * scale n := by ring

end
end LearningDynamicsProp319

#print axioms LearningDynamicsProp319.empirical_error_count
#print axioms LearningDynamicsProp319.finite_sample_good
#print axioms LearningDynamicsProp319.bounds_of_good
#print axioms LearningDynamicsProp319.finite_sample_reliability
#print axioms LearningDynamicsProp319.almost_sure_uniform_rate
