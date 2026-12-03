import SharpUniform
import Mathlib.Probability.Independence.Basic
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic

open Set MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace LearningDynamicsDKW

/-- Sharp two-sided inequality on the uniform product model. -/
theorem sharp_uniform_dkw {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {n : ℕ} (hn : 0 < n)
    (U : Fin n → Ω → ℝ) (hm : ∀ i, Measurable (U i)) (hi : iIndepFun U μ)
    (hUnit : ∀ i, ∀ᵐ ω ∂μ, U i ω ∈ Icc (0:ℝ) 1)
    (huLT : ∀ i t, t ∈ Ioo (0 : ℝ) 1 → μ {ω | U i ω < t} = ENNReal.ofReal t)
    (huLE : ∀ i t, t ∈ Icc (0 : ℝ) 1 → μ {ω | U i ω ≤ t} = ENNReal.ofReal t)
    {ε : ℝ} (he : 0 ≤ ε) :
    μ {ω | ∃ t ∈ Icc (0:ℝ) 1, ε < |empiricalCDF (fun i => U i ω) t-t|} ≤
      ENNReal.ofReal (2*Real.exp (-2*(n:ℝ)*ε^2)) := by
  have upper (V : Fin n → Ω → ℝ) (vm : ∀ i, Measurable (V i))
      (vi : iIndepFun V μ) (vUnit : ∀ i, ∀ᵐ ω ∂μ, V i ω ∈ Icc (0:ℝ) 1)
      (vLT : ∀ i t, t ∈ Ioo (0:ℝ) 1 → μ {ω | V i ω < t} = ENNReal.ofReal t) :
      μ {ω | ∃ t ∈ Icc (0:ℝ) 1, ε < empiricalCDF (fun i => V i ω) t-t} ≤
        ENNReal.ofReal (Real.exp (-2*(n:ℝ)*ε^2)) := by
    have eq : μ {ω | ∃ t ∈ Icc (0:ℝ) 1, ε < empiricalCDF (fun i => V i ω) t-t} =
        μ (CountCrossing (fun ω i => V i ω) ε) := by
      apply measure_congr
      filter_upwards [ae_all_iff.2 vUnit] with ω hω
      exact propext (strictCount_at_crossing_iff hω he)
    rw [eq]
    exact sharp_uniform_count_crossing μ hn V vm vi
      (fun i => (vUnit i).mono (fun _ hx => hx.1)) vLT he
  let V : Fin n → Ω → ℝ := fun i ω => 1-U i ω
  have vm : ∀ i, Measurable (V i) := fun i => measurable_const.sub (hm i)
  have vi : iIndepFun V μ := hi.comp (fun _ x => 1-x) (fun _ => measurable_const.sub measurable_id)
  have vUnit : ∀ i, ∀ᵐ ω ∂μ, V i ω ∈ Icc (0:ℝ) 1 := fun i =>
    (hUnit i).mono fun ω hω => ⟨by dsimp [V]; linarith [hω.2],by dsimp [V]; linarith [hω.1]⟩
  have vLT : ∀ i t, t ∈ Ioo (0:ℝ) 1 → μ {ω | V i ω < t} = ENNReal.ofReal t := by
    intro i t ht
    have e : {ω | V i ω < t} = {ω | U i ω ≤ 1-t}ᶜ := by
      ext ω
      change 1-U i ω < t ↔ ¬U i ω ≤ 1-t
      rw [not_le]
      constructor <;> intro h <;> linarith
    rw [e, prob_compl_eq_one_sub (measurableSet_le (hm i) measurable_const),
      huLE i _ ⟨by linarith [ht.2],by linarith [ht.1]⟩]
    rw [← ENNReal.ofReal_one, ← ENNReal.ofReal_sub 1 (sub_nonneg.mpr ht.2.le)]
    congr 1
    ring
  exact two_sided_uniform_of_one_sided hn μ (fun ω i => U i ω) ε
    (upper U hm hi hUnit huLT) (upper V vm vi vUnit vLT)

/-- The sharp Dvoretzky–Kiefer–Wolfowitz–Massart inequality, including atoms. -/
theorem dkw_massart {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (ν : Measure ℝ) [IsProbabilityMeasure ν]
    {n : ℕ} (hn : 0 < n) (X : Fin n → Ω → ℝ)
    (hm : ∀ i, Measurable (X i)) (hi : iIndepFun X μ)
    (hLaw : ∀ i, μ.map (X i) = ν) {ε : ℝ} (he : 0 ≤ ε) :
    μ {ω | ∃ t : ℝ, ε < |empiricalCDF (fun i => X i ω) t - cdf ν t|} ≤
      ENNReal.ofReal (2*Real.exp (-2*(n:ℝ)*ε^2)) := by
  let ρ := (volume : Measure ℝ).restrict (Ioo 0 1)
  haveI : IsProbabilityMeasure ρ := ⟨by simp [ρ,Real.volume_Ioo]⟩
  let R : Measure (Fin n → ℝ) := Measure.pi (fun _ => ρ)
  let U (i : Fin n) (x : Fin n → ℝ) := x i
  have vm : ∀ i, Measurable (U i) := measurable_pi_apply
  have vi : iIndepFun U R := iIndepFun_pi (X := fun _ => id) (fun _ => aemeasurable_id)
  have vmap (i : Fin n) : R.map (U i) = ρ :=
    (measurePreserving_eval (fun _ : Fin n => ρ) i).map_eq
  have vUnit (i : Fin n) : ∀ᵐ x ∂R, U i x ∈ Ioo (0:ℝ) 1 := by
    apply (ae_map_iff (vm i).aemeasurable measurableSet_Ioo).mp
    rw [vmap i]
    exact ae_restrict_mem measurableSet_Ioo
  have vLT (i : Fin n) (t : ℝ) (ht : t ∈ Ioo (0:ℝ) 1) :
      R {x | U i x < t} = ENNReal.ofReal t := by
    change R ((U i) ⁻¹' Iio t) = _
    rw [← Measure.map_apply (vm i) measurableSet_Iio, vmap]
    unfold ρ
    rw [Measure.restrict_apply measurableSet_Iio]
    have hset : Iio t ∩ Ioo 0 1 = Ioo 0 t := by
      ext x
      exact ⟨fun h => ⟨h.2.1,h.1⟩,fun h => ⟨h.2,h.1,h.2.trans ht.2⟩⟩
    rw [hset,Real.volume_Ioo,sub_zero]
  have vLE (i : Fin n) (t : ℝ) (ht : t ∈ Icc (0:ℝ) 1) :
      R {x | U i x ≤ t} = ENNReal.ofReal t := by
    change R ((U i) ⁻¹' Iic t) = _
    rw [← Measure.map_apply (vm i) measurableSet_Iic, vmap]
    rcases eq_or_lt_of_le ht.2 with rfl | ht1
    · unfold ρ
      rw [Measure.restrict_apply measurableSet_Iic]
      have hset : Iic (1:ℝ) ∩ Ioo 0 1 = Ioo 0 1 := by
        ext x
        exact ⟨And.right,fun h => ⟨h.2.le,h⟩⟩
      rw [hset,Real.volume_Ioo,sub_zero]
    · unfold ρ
      rw [Measure.restrict_apply measurableSet_Iic]
      have hset : Iic t ∩ Ioo 0 1 = Ioc 0 t := by
        ext x
        exact ⟨fun h => ⟨h.2.1,h.1⟩,fun h => ⟨h.2,h.1,h.2.trans_lt ht1⟩⟩
      rw [hset,Real.volume_Ioc,sub_zero]
  exact dkw_of_uniform_reference μ R ν X U ε hm vm hi vi hLaw vUnit vLE
    (sharp_uniform_dkw R hn U vm vi (fun i => (vUnit i).mono (fun _ h => Ioo_subset_Icc_self h))
      vLT vLE he)

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.sharp_uniform_dkw
#print axioms LearningDynamicsDKW.dkw_massart

namespace LearningDynamicsDKW

/-- Apply the sharp theorem twice to the same sample. No independence
between the two derived score sequences is required. -/
theorem joint_score_dkw {Ω Z : Type*} [MeasurableSpace Ω] [MeasurableSpace Z]
    (μ : Measure Ω) [IsProbabilityMeasure μ] (ν : Measure Z) [IsProbabilityMeasure ν]
    {n : ℕ} (hn : 0 < n) (X : Fin n → Ω → Z)
    (hm : ∀ i, Measurable (X i)) (hi : iIndepFun X μ) (hLaw : ∀ i, μ.map (X i) = ν)
    (score masked : Z → ℝ) (hs : Measurable score) (ht : Measurable masked)
    {δ : ℝ} (hd0 : 0 < δ) (hd1 : δ < 1) :
    let ε := Real.sqrt (Real.log (4 / δ) / (2 * n))
    let A : Set Ω := {ω | ∃ t : ℝ, ε <
      |empiricalCDF (fun i => score (X i ω)) t - cdf (ν.map score) t|}
    let B : Set Ω := {ω | ∃ t : ℝ, ε <
      |empiricalCDF (fun i => masked (X i ω)) t - cdf (ν.map masked) t|}
    μ (A ∪ B) ≤ ENNReal.ofReal δ := by
  let ε := Real.sqrt (Real.log (4 / δ) / (2 * n))
  have hh (g : Z → ℝ) (hg : Measurable g) :
      μ {ω | ∃ t : ℝ, ε <
        |empiricalCDF (fun i => g (X i ω)) t - cdf (ν.map g) t|} ≤
          ENNReal.ofReal (2*Real.exp (-2*(n:ℝ)*ε^2)) := by
    haveI := Measure.isProbabilityMeasure_map hg.aemeasurable (μ := ν)
    exact dkw_massart μ (ν.map g) hn (fun i => g ∘ X i)
      (fun i => hg.comp (hm i)) (hi.comp (fun _ => g) (fun _ => hg))
      (fun i => by rw [← Measure.map_map hg (hm i),hLaw]) (Real.sqrt_nonneg _)
  exact joint_failure_bound_of_dkw hn μ hd0 hd1
    (fun ω i => score (X i ω)) (fun ω i => masked (X i ω)) (ν.map score) (ν.map masked)
    (hh score hs) (hh masked ht)

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.joint_score_dkw
