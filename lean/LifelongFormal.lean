import LearningDynamics

open MeasureTheory Set
open scoped ENNReal
set_option warningAsError true

namespace LearningDynamics

/-- Environment-dependent sampling law on a probability space. The
rectangle identity specifies the law of each sample conditional on its
current environment; it imposes no independence across stages. -/
structure EnvironmentSampling {Ω X E : Type*}
    [MeasurableSpace Ω] [MeasurableSpace X] [MeasurableSpace E]
    (ν : Measure Ω) (laws : EnvironmentFamily X E)
    (env : Ω → ℕ → E) (sample : Ω → ℕ → X) : Prop where
  measurable_env : ∀ i, Measurable (fun ω => env ω i)
  measurable_sample : ∀ i, Measurable (fun ω => sample ω i)
  measurable_law_eval : ∀ i D, MeasurableSet D →
    AEMeasurable (fun ω => (laws.measure (env ω i)) D) ν
  rectangles : ∀ i B D, MeasurableSet B → MeasurableSet D →
    ν ({ω | env ω i ∈ B} ∩ {ω | sample ω i ∈ D}) =
      ∫⁻ ω in {ω | env ω i ∈ B}, (laws.measure (env ω i)) D ∂ν

/-- For a deterministic current environment, the conditional-law
identity reduces to the ordinary marginal law of the sample. -/
theorem EnvironmentSampling.map_sample_of_fixed_env {Ω X E : Type*}
    [MeasurableSpace Ω] [MeasurableSpace X] [MeasurableSpace E]
    {ν : Measure Ω} [IsProbabilityMeasure ν] {laws : EnvironmentFamily X E}
    {env : Ω → ℕ → E} {sample : Ω → ℕ → X}
    (h : EnvironmentSampling ν laws env sample) (i : ℕ) (e : E)
    (he : ∀ ω, env ω i = e) :
    Measure.map (fun ω => sample ω i) ν = laws.measure e := by
  ext D hD
  rw [Measure.map_apply (h.measurable_sample i) hD]
  simpa [he] using h.rectangles i Set.univ D MeasurableSet.univ hD

/-- Definition 4.1. Each realization carries the given learning
recurrence and both next-environment retention tests. The sample laws
describe the family of realizations, not a probability for a fixed path. -/
structure LifelongLearningProcess {Ω X E A : Type*}
    [MeasurableSpace Ω] [MeasurableSpace X] [MeasurableSpace E]
    (ν : Measure Ω) [IsProbabilityMeasure ν]
    (dataTopology : TopologicalSpace X) (laws : EnvironmentFamily X E)
    (model : Learner X E A) (evaluate : A → E → ℝ)
    (memory : A → ℝ) (ε : ℝ) where
  tolerance_pos : 0 < ε
  path : Ω → LifelongPath model evaluate memory ε
  sampling : EnvironmentSampling ν laws (fun ω => (path ω).env) (fun ω => (path ω).sample)

/-- Definition 4.2. Each realization carries a finite learner family
at each stage, persistent indices and updates, aggregate performance,
and retention of memory measured on the vector of individual actions. -/
structure LifelongEnsembleLearningProcess {Ω X E A : Type}
    [MeasurableSpace Ω] [MeasurableSpace X] [MeasurableSpace E]
    (ν : Measure Ω) [IsProbabilityMeasure ν]
    (dataTopology : TopologicalSpace X) (laws : EnvironmentFamily X E)
    (evaluate : A → E → ℝ) (memory : ∀ n, (Fin n → A) → ℝ) (ε : ℝ) where
  tolerance_pos : 0 < ε
  path : Ω → LifelongEnsemblePath X E A evaluate memory ε
  sampling : EnvironmentSampling ν laws (fun ω => (path ω).env) (fun ω => (path ω).sample)

end LearningDynamics

#print axioms LearningDynamics.EnvironmentSampling
#print axioms LearningDynamics.EnvironmentSampling.map_sample_of_fixed_env
#print axioms LearningDynamics.LifelongLearningProcess
#print axioms LearningDynamics.LifelongEnsembleLearningProcess
