import LearningDynamics

open Set Filter MeasureTheory
open scoped ENNReal Topology
noncomputable section

namespace LearningDynamics

/-- A stage records the model's prediction on its domain and the true label
in its native label set. The numerical results only use these induced maps. -/
structure SingleStage (X : Type*) where
  size : ℕ
  size_ge_two : 2 ≤ size
  domain : Set X
  predict : X → Law size
  truth : X → Fin size

def SingleStage.localEntropy {X : Type*} (u : SingleStage X) : X → ℝ :=
  withUncovered u.domain (fun x => entropy (u.predict x))

def SingleStage.localLoss {X : Type*} (u : SingleStage X) (x : X) : ℝ≥0∞ := by
  classical
  exact if x ∈ u.domain then extendedLoss (u.predict x) (u.truth x) else 1

/-- Definition 2.5 with extended cross entropy: only the initial
term may be infinite in a strictly decreasing process. -/
structure SingleLearningProcess {X : Type*} [MeasurableSpace X] (μ : Measure X) where
  stage : ℕ → SingleStage X
  measurable_domain : ∀ k, MeasurableSet (stage k).domain
  increasing : Monotone (fun k => (stage k).domain)
  decreasing : StrictAnti (fun k => ∫⁻ x, (stage k).localLoss x ∂μ)

def SingleLearningProcess.successful {X : Type*} [MeasurableSpace X] {μ : Measure X}
    (U : SingleLearningProcess μ) : Prop :=
  Tendsto (fun k => ∫⁻ x, (U.stage k).localLoss x ∂μ) atTop (𝓝 0)

private theorem envelope_range {n : ℕ} (hn : 2 ≤ n) {e : ℝ} (he : 0 ≤ e) :
    0 ≤ omegaBound n e ∧ omegaBound n e ≤ 1 := by
  constructor
  · simpa only [omegaBound_zero] using
      omegaBound_monotoneOn hn (show 0 ∈ Ici (0 : ℝ) by simp) he he
  · by_cases h : e ≤ 1
    · simpa only [omegaBound_one hn] using
        omegaBound_monotoneOn hn he (show 1 ∈ Ici (0 : ℝ) by simp) h
    · unfold omegaBound tailMass
      rw [min_eq_right (le_of_not_ge h)]
      simpa only [omegaBound, tailMass, min_self] using (omegaBound_one hn).le

private theorem SingleStage.integrated_bound {X : Type*} [MeasurableSpace X]
    (μ : Measure X) [IsFiniteMeasure μ] [NeZero μ] (u : SingleStage X)
    (hH : AEMeasurable u.localEntropy μ) (hE : AEMeasurable u.localLoss μ)
    (hf : (∫⁻ x, u.localLoss x ∂μ) ≠ ⊤) :
    (∫ x, u.localEntropy x ∂μ) ≤ μ.real univ * omegaBound u.size
      ((∫⁻ x, u.localLoss x ∂μ).toReal / μ.real univ) := by
  let e (x : X) := (u.localLoss x).toReal
  have hfin := ae_lt_top' hE hf
  have he : Integrable e μ := integrable_toReal_of_lintegral_ne_top hE hf
  have ha (x : X) : 0 ≤ u.localEntropy x ∧ u.localEntropy x ≤ 1 := by
    by_cases hx : x ∈ u.domain
    · simpa [SingleStage.localEntropy, withUncovered, hx] using
        And.intro (entropy_nonneg u.size_ge_two (u.predict x)) (entropy_le_one u.size_ge_two (u.predict x))
    · simp [SingleStage.localEntropy, withUncovered, hx]
  have h₁ : Integrable (fun _ : X => (1 : ℝ)) μ := integrable_const _
  have hh : Integrable u.localEntropy μ :=
    h₁.mono' hH.aestronglyMeasurable (Eventually.of_forall fun x => by
      rw [Real.norm_eq_abs, abs_of_nonneg (ha x).1]
      exact (ha x).2)
  have hω : Integrable (omegaBound u.size ∘ e) μ :=
    h₁.mono' ((omegaBound_continuous u.size).measurable.comp_aemeasurable
      he.aemeasurable).aestronglyMeasurable (Eventually.of_forall fun x => by
      have h := envelope_range u.size_ge_two (ENNReal.toReal_nonneg (a := u.localLoss x))
      change ‖omegaBound u.size (u.localLoss x).toReal‖ ≤ 1
      rw [Real.norm_eq_abs, abs_of_nonneg h.1]
      exact h.2)
  rw [← integral_toReal hE hfin]
  apply quantitative_bound_measure μ u.size_ge_two e u.localEntropy he hh hω
  · exact Eventually.of_forall fun _ => ENNReal.toReal_nonneg
  · filter_upwards [hfin] with x hxf
    by_cases hx : x ∈ u.domain
    · have hp' : (u.predict x).prob (u.truth x) ≠ 0 := by
        intro hz
        simp [SingleStage.localLoss, hx, extendedLoss, hz] at hxf
      have hp := lt_of_le_of_ne ((u.predict x).nonneg (u.truth x)) hp'.symm
      have hl : 0 ≤ logLoss (u.predict x) (u.truth x) := by
        apply div_nonneg (neg_nonneg.mpr (Real.log_nonpos hp.le ((u.predict x).le_one _)))
        exact Real.log_nonneg (by exact_mod_cast ((by decide : 1 ≤ 2).trans u.size_ge_two))
      simpa [e, SingleStage.localEntropy, withUncovered, hx, SingleStage.localLoss,
        extendedLoss, hp', ENNReal.toReal_ofReal hl] using
        entropy_le_omega u.size_ge_two (u.predict x) (u.truth x) hp
    · simp [e, SingleStage.localEntropy, withUncovered, hx, SingleStage.localLoss,
        omegaBound_one u.size_ge_two]

private theorem null_subsequence_exact (s : ℕ → ℝ) (h₀ : ∀ k, 0 ≤ s k)
    (hlim : Tendsto s atTop (𝓝 0)) :
    ∃ z : ℕ → ℕ, StrictMono z ∧ (StrictAnti (s ∘ z) ∨ ∀ k, s (z k) = 0) ∧ Tendsto (s ∘ z) atTop (𝓝 0) := by
  by_cases hz : ∀ k, ∃ j > k, s j = 0
  · let z : ℕ → ℕ := Nat.rec ((hz 0).choose) (fun _ k => (hz k).choose)
    have hm : StrictMono z := strictMono_nat_of_lt_succ (fun k => (hz (z k)).choose_spec.1)
    have hv : ∀ k, s (z k) = 0 := by
      intro k
      cases k with
      | zero => exact (hz 0).choose_spec.2
      | succ k => exact (hz (z k)).choose_spec.2
    exact ⟨z,hm,Or.inr hv,hlim.comp hm.tendsto_atTop⟩
  · push_neg at hz
    obtain ⟨k,hk⟩ := hz
    have hpos (j) (hj : k+1 ≤ j) : 0 < s j :=
      lt_of_le_of_ne (h₀ j) (Ne.symm (hk j (by omega)))
    have hnxt (j) (hj : k+1 ≤ j) : ∃ i > j, s i < s j := by
      obtain ⟨N,hN⟩ := eventually_atTop.mp ((tendsto_order.mp hlim).2 _ (hpos j hj))
      exact ⟨max (j+1) N, (Nat.lt_succ_self j).trans_le (le_max_left _ _), hN _ (le_max_right _ _)⟩
    let z' : ℕ → {j : ℕ // k+1 ≤ j} :=
      Nat.rec ⟨k+1, le_rfl⟩ (fun _ j =>
        ⟨(hnxt j.val j.property).choose, j.property.trans (hnxt j.val j.property).choose_spec.1.le⟩)
    let z : ℕ → ℕ := fun j => (z' j).val
    have hm : StrictMono z := strictMono_nat_of_lt_succ (fun j =>
      (hnxt (z' j).val (z' j).property).choose_spec.1)
    have ha : StrictAnti (s ∘ z) := strictAnti_nat_of_succ_lt (fun j =>
      (hnxt (z' j).val (z' j).property).choose_spec.2)
    exact ⟨z,hm,Or.inl ha,hlim.comp hm.tendsto_atTop⟩


/-- Theorem 2.8 from an infinite sequence of actual model predictions.
Loss is extended-valued, so an infinite first loss is permitted. The
subprocess preserves both increasing coverage and strictly decreasing loss. -/
theorem single_model_law_exact {X : Type*} [MeasurableSpace X] (μ : Measure X)
    [IsFiniteMeasure μ] {C : ℕ} (U : ℕ → SingleStage X)
    (hC : ∀ k, (U k).size ≤ C)
    (hH : ∀ k, AEMeasurable (U k).localEntropy μ)
    (hE : ∀ k, AEMeasurable (U k).localLoss μ)
    (hinc : Monotone (fun k => (U k).domain))
    (hdec : StrictAnti (fun k => ∫⁻ x, (U k).localLoss x ∂μ))
    (hs : Tendsto (fun k => ∫⁻ x, (U k).localLoss x ∂μ) atTop (𝓝 0)) :
    let H := fun k => ∫ x, (U k).localEntropy x ∂μ
    Tendsto H atTop (𝓝 0) ∧
      ∃ σ : ℕ → ℕ, StrictMono σ ∧ (StrictAnti (H ∘ σ) ∨ ∀ k, H (σ k) = 0) ∧ Tendsto (H ∘ σ) atTop (𝓝 0) ∧
        Monotone (fun k => (U (σ k)).domain) ∧
        StrictAnti (fun k => ∫⁻ x, (U (σ k)).localLoss x ∂μ) ∧
        Tendsto (fun k => ∫⁻ x, (U (σ k)).localLoss x ∂μ) atTop (𝓝 0) := by
  intro H
  have hH0 (k : ℕ) : 0 ≤ H k := by
    apply integral_nonneg
    intro x
    by_cases hx : x ∈ (U k).domain
    · simpa [SingleStage.localEntropy, withUncovered, hx] using
        entropy_nonneg (U k).size_ge_two ((U k).predict x)
    · simp [SingleStage.localEntropy, withUncovered, hx]
  have hlim : Tendsto H atTop (𝓝 0) := by
    by_cases hμ : μ = 0
    · simp [H, hμ]
    · letI : NeZero μ := ⟨hμ⟩
      let M := μ.real univ
      let g (i : Fin (C+1)) (s : ℝ) := M * omegaBound i.val (s / M)
      have hg (i : Fin (C+1)) : Tendsto (g i) (𝓝 0) (𝓝 0) := by
        have hc : Continuous (g i) := continuous_const.mul
          ((omegaBound_continuous i.val).comp (continuous_id.div_const M))
        simpa [g] using hc.continuousAt (x := 0).tendsto
      let E (k : ℕ) := ∫⁻ x, (U k).localLoss x ∂μ
      have hs' : Tendsto (fun k => (E (k+1)).toReal) atTop (𝓝 0) := by
        have hshift : Tendsto (fun k : ℕ => k+1) atTop atTop :=
          (show StrictMono (fun k : ℕ => k+1) from fun a b hab => Nat.add_lt_add_right hab 1).tendsto_atTop
        simpa [E, Function.comp_def] using
          (ENNReal.continuousAt_toReal ENNReal.zero_ne_top).tendsto.comp (hs.comp hshift)
      have hz : Tendsto (fun k => H (k+1)) atTop (𝓝 0) :=
        vanishing_for_finite_envelopes g hg _ _ hs' (fun k => hH0 (k+1)) (by
          intro k
          let i : Fin (C+1) := ⟨(U (k+1)).size, Nat.lt_succ_of_le (hC (k+1))⟩
          have hf : E (k+1) ≠ ⊤ := ne_top_of_lt
            (hdec (Nat.succ_pos k) : E (k+1) < E 0)
          exact ⟨i, (U (k+1)).integrated_bound μ (hH (k+1)) (hE (k+1)) hf⟩)
      exact (tendsto_add_atTop_iff_nat 1).mp hz
  obtain ⟨σ, hσ, hanti, ht⟩ := null_subsequence_exact H hH0 hlim
  exact ⟨hlim, σ, hσ, hanti, ht, hinc.comp hσ.monotone,
    hdec.comp_strictMono hσ, hs.comp hσ.tendsto_atTop⟩

end LearningDynamics

#print axioms LearningDynamics.single_model_law_exact
