import LearningDynamics

open scoped ENNReal Topology
open MeasureTheory Set Filter
noncomputable section

namespace LearningDynamics

/-- Ensemble cross-entropy is the integral of the sum of the active
models' native losses, with the unit penalty off the knowledge domain. -/
def Ensemble.crossEntropy {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) (μ : Measure X) : ℝ≥0∞ :=
  ∫⁻ x, U.localSumLoss x ∂μ

theorem Ensemble.localSumLoss_uncovered {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) {x : X} (hx : x ∉ U.knowledgeDomain) :
    U.localSumLoss x = 1 := by
  classical
  have h : ¬ 0 < (U.active x).card := by
    intro h
    obtain ⟨i, hi⟩ := Finset.card_pos.mp h
    exact hx (Set.mem_iUnion.mpr ⟨i, U.mem_active.mp hi⟩)
  simp [Ensemble.localSumLoss, h]

/-- Definition 3.10: an infinite sequence of ensembles with constituent
injections. Its decreasing loss is the computed cross-entropy, not
an independent sequence supplied as an extra field. -/
structure NativeEnsembleLearningProcess {X : Type*} [MeasurableSpace X]
    (C : ℕ) (μ : Measure X) where
  state : ℕ → Ensemble (X := X) C
  identify : ∀ k, Fin (state k).count ↪ Fin (state (k+1)).count
  increasing : Monotone (fun k => (state k).knowledgeDomain)
  decreasing : StrictAnti (fun k => (state k).crossEntropy μ)

namespace NativeEnsembleLearningProcess

def loss {X : Type*} [MeasurableSpace X] {C : ℕ} {μ : Measure X}
    (P : NativeEnsembleLearningProcess C μ) (k : ℕ) : ℝ≥0∞ :=
  (P.state k).crossEntropy μ

def successful {X : Type*} [MeasurableSpace X] {C : ℕ} {μ : Measure X}
    (P : NativeEnsembleLearningProcess C μ) : Prop :=
  Tendsto P.loss atTop (𝓝 0)

/-- A learner in stage k+1 is new exactly when no old learner maps to it. -/
def created {X : Type*} [MeasurableSpace X] {C : ℕ} {μ : Measure X}
    (P : NativeEnsembleLearningProcess C μ) (k : ℕ) (i : Fin (P.state (k+1)).count) : Prop :=
  i ∉ Set.range (P.identify k)

/-- A previously active learner is annihilated when its next domain is empty.
The injected learner index remains present, as in the paper. -/
def annihilated {X : Type*} [MeasurableSpace X] {C : ℕ} {μ : Measure X}
    (P : NativeEnsembleLearningProcess C μ) (k : ℕ) (i : Fin (P.state k).count) : Prop :=
  ((P.state k).domain i).Nonempty ∧ (P.state (k+1)).domain (P.identify k i) = ∅

/-- Forget the equation for the loss to use the weaker legacy abstraction. -/
def toEnsembleLearningProcess {X : Type*} [MeasurableSpace X] {C : ℕ} {μ : Measure X}
    (P : NativeEnsembleLearningProcess C μ) : EnsembleLearningProcess (X := X) C :=
  ⟨P.state, P.identify, P.increasing, P.loss, P.decreasing⟩

theorem successful_iff_legacy {X : Type*} [MeasurableSpace X] {C : ℕ} {μ : Measure X}
    (P : NativeEnsembleLearningProcess C μ) :
    P.successful ↔ P.toEnsembleLearningProcess.successful :=
  Iff.rfl

end NativeEnsembleLearningProcess
end LearningDynamics

#print axioms LearningDynamics.Ensemble.localSumLoss_uncovered
#print axioms LearningDynamics.NativeEnsembleLearningProcess
#print axioms LearningDynamics.NativeEnsembleLearningProcess.successful_iff_legacy
