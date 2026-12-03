import Prop319

open Set MeasureTheory
open scoped ENNReal

namespace LearningDynamics

noncomputable section
open Classical

/-- Definition 3.18: a fixed JS score and deterministic predictions on
the measured data space. The validation sample is supplied separately. -/
structure ValidationCore (X : Type*) [MeasurableSpace X] (C : ℕ) where
  score : X → ℝ
  score_mem : ∀ x, score x ∈ Icc (0 : ℝ) 1
  score_measurable : Measurable score
  predict : X → Fin C
  truth : X → Fin C
  predict_measurable : Measurable predict
  truth_measurable : Measurable truth

namespace ValidationCore

variable {X : Type*} [MeasurableSpace X] {C : ℕ} (v : ValidationCore X C)

def accepted (t : ℝ) : Set X := jsCore v.score t

def wrong : Set X := {x | v.predict x ≠ v.truth x}

theorem accepted_measurable (t : ℝ) : MeasurableSet (v.accepted t) :=
  v.score_measurable measurableSet_Iic

theorem wrong_measurable : MeasurableSet v.wrong :=
  (measurableSet_eq_fun_of_countable v.predict_measurable v.truth_measurable).compl

def populationCoverage (ν : Measure X) (t : ℝ) : ℝ := ν.real (v.accepted t)

def populationErrors (ν : Measure X) (t : ℝ) : ℝ := ν.real (v.accepted t ∩ v.wrong)

def acceptedCount {n : ℕ} (s : Fin n → X) (t : ℝ) : ℕ :=
  (Finset.univ.filter (fun i => s i ∈ v.accepted t)).card

def errorCount {n : ℕ} (s : Fin n → X) (t : ℝ) : ℕ :=
  (Finset.univ.filter (fun i => s i ∈ v.accepted t ∩ v.wrong)).card

def empiricalCoverage {n : ℕ} (s : Fin n → X) (t : ℝ) : ℝ := (v.acceptedCount s t : ℝ) / n

/-- Partial form, recording the paper's positive-coverage domain. -/
def populationAccuracy (ν : Measure X) (t : ℝ) : Option ℝ :=
  if 0 < v.populationCoverage ν t then
    some (coreAccuracy (v.populationCoverage ν t) (v.populationErrors ν t))
  else none

/-- The empirical ratio is defined when at least one observation is accepted. -/
def empiricalAccuracy {n : ℕ} (s : Fin n → X) (t : ℝ) : Option ℝ :=
  if 0 < v.acceptedCount s t then
    some (1 - (v.errorCount s t : ℝ) / v.acceptedCount s t)
  else none

/-- Taking the value one on an empty population core is the total extension
used by real division in the concentration calculations. -/
theorem populationAccuracy_total (ν : Measure X) (t : ℝ) :
    (v.populationAccuracy ν t).getD 1 =
      coreAccuracy (LearningDynamicsProp319.coverage ν v.score t)
        (LearningDynamicsProp319.errorMass ν v.score v.wrong t) := by
  change _ = coreAccuracy (v.populationCoverage ν t) (v.populationErrors ν t)
  by_cases h : 0 < v.populationCoverage ν t
  · simp [populationAccuracy, h]
  · have hzero : v.populationCoverage ν t = 0 :=
      le_antisymm (le_of_not_gt h) measureReal_nonneg
    simp [populationAccuracy, hzero, coreAccuracy]

theorem coverage_eq_validation_coverage (ν : Measure X) (t : ℝ) :
    v.populationCoverage ν t = LearningDynamicsProp319.coverage ν v.score t := rfl

theorem empiricalCoverage_eq_validation_empirical {n : ℕ} (s : Fin n → X) (t : ℝ) :
    v.empiricalCoverage s t = LearningDynamicsProp319.empirical s v.score t := rfl

/-- Explicit error counts and the DKW masked score give identical empirical
accuracy. The total extension assigns one when no observation is accepted. -/
theorem empiricalAccuracy_total {n : ℕ} (hn : 0 < n) (s : Fin n → X)
    {t : ℝ} (ht : t ≤ 1) :
    (v.empiricalAccuracy s t).getD 1 =
      coreAccuracy (LearningDynamicsProp319.empirical s v.score t)
        (LearningDynamicsProp319.empirical s (LearningDynamicsDKW.maskedScore v.score v.wrong) t) := by
  rw [LearningDynamicsProp319.empirical_error_count _ _ _ ht, ← v.empiricalCoverage_eq_validation_empirical]
  change _ = coreAccuracy ((v.acceptedCount s t : ℝ) / n) ((v.errorCount s t : ℝ) / n)
  by_cases hc : 0 < v.acceptedCount s t
  · have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    have hc' : (v.acceptedCount s t : ℝ) ≠ 0 := by exact_mod_cast hc.ne'
    simp only [empiricalAccuracy, if_pos hc, Option.getD_some, coreAccuracy]
    congr 1
    field_simp
  · have hz : v.acceptedCount s t = 0 := Nat.eq_zero_of_not_pos hc
    simp [empiricalAccuracy, hz, coreAccuracy]

end ValidationCore
end
end LearningDynamics

#print axioms LearningDynamics.ValidationCore.populationAccuracy_total
#print axioms LearningDynamics.ValidationCore.empiricalAccuracy_total
