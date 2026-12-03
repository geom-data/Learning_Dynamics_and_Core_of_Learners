import SharpHandoff
import UniformMGF

open MeasureTheory ProbabilityTheory Set Real
open scoped ENNReal

namespace LearningDynamicsDKW

/-- Sharp finite crossing bound for a uniform sample, conditional only on
the construction of the reverse submartingale for a positive tilt. -/
theorem uniform_finite_crossing_of_reverse_submartingale {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {n m : ℕ} {ε a : ℝ}
    (he : 0 < ε) (ha : 0 < a) (hab : a < 1-ε)
    (U : Fin n → Ω → ℝ) (hm : ∀ i, Measurable (U i)) (hi : iIndepFun U μ)
    (grid : ℕ → ℝ) (hg0 : ∀ k, 0 < grid k)
    (hgrid : ∀ k ≤ m, grid k ∈ Icc a (1-ε))
    (hu : ∀ i, μ {ω | U i ω < grid m} = ENNReal.ofReal (grid m))
    (hprocess : ∀ l > 0, ∃ 𝒢 : Filtration ℕ ‹MeasurableSpace Ω›,
      Submartingale (fun k x => (1+l/grid k)^(countLT (fun i => U i x) (grid k))) 𝒢 μ) :
    μ {ω | ∃ k ≤ m, (n : ℝ)*(grid k+ε) ≤ countLT (fun i => U i ω) (grid k)} ≤
      ENNReal.ofReal (exp (-2*(n : ℝ)*ε^2)) := by
  apply finite_crossing_of_reverse_submartingale μ he ha hab grid hg0 hgrid
  intro l hl
  obtain ⟨𝒢,hsub⟩ := hprocess l hl
  exact ⟨𝒢,hsub,by
    rw [uniform_count_mgf μ U hm hi (hg0 m) hu, Real.exp_nat_mul,
      Real.exp_log (by positivity)]⟩

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.uniform_finite_crossing_of_reverse_submartingale
