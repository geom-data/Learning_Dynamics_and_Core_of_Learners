import LearningDynamicsVerification

open scoped ENNReal BigOperators Topology
open Filter MeasureTheory Set

namespace LearningDynamics
noncomputable section

/-- Inverse of the native entropy envelope on the increasing branch [0,1]. -/
def envelopeInverse (n : ℕ) (z : ℝ) : ℝ := by
  classical
  exact if h : ∃ d ∈ Icc (0 : ℝ) 1, omegaBound n d = z then h.choose else 1

theorem envelopeInverse_spec {n : ℕ} (hn : 2 ≤ n) {z : ℝ} (hz : z ∈ Icc (0 : ℝ) 1) :
    envelopeInverse n z ∈ Icc (0 : ℝ) 1 ∧ omegaBound n (envelopeInverse n z) = z := by
  classical
  have h : z ∈ Icc (omegaBound n 0) (omegaBound n 1) := by
    rwa [omegaBound_zero, omegaBound_one hn]
  have ex : ∃ d ∈ Icc (0 : ℝ) 1, omegaBound n d = z :=
    intermediate_value_Icc zero_le_one (omegaBound_continuous n).continuousOn h
  rw [envelopeInverse, dif_pos ex]
  exact ex.choose_spec

/-- The paper's minimum over all possible native label counts, inclusive. -/
def exactCoreCutoff (C K : ℕ) (p : ℝ) : ℝ :=
  let A := (Finset.Icc 2 C).image (fun t => envelopeInverse t (p / (K : ℝ)))
  if h : A.Nonempty then A.min' h else 1

theorem exactCoreCutoff_spec {C K : ℕ} (hC : 2 ≤ C) (hK : 0 < K) {p : ℝ}
    (hp : 0 < p) (hp₁ : p < 1) :
    0 < exactCoreCutoff C K p ∧ exactCoreCutoff C K p ≤ 1 ∧
    ∀ n ∈ Finset.Icc 2 C, ∀ e ∈ Ico (0 : ℝ) (exactCoreCutoff C K p),
      omegaBound n e < p / (K : ℝ) := by
  classical
  let z := p / (K : ℝ)
  have hKr : 0 < (K : ℝ) := by exact_mod_cast hK
  have hK₁ : (1 : ℝ) ≤ K := by exact_mod_cast hK
  have hz : 0 < z := div_pos hp hKr
  have hz₁ : z < 1 := (div_lt_iff₀ hKr).2 (by linarith)
  let A := (Finset.Icc 2 C).image (fun t => envelopeInverse t z)
  have hA : A.Nonempty := ⟨_, Finset.mem_image_of_mem _ (Finset.mem_Icc.mpr ⟨hC, le_rfl⟩)⟩
  have hδ : exactCoreCutoff C K p = A.min' hA := dif_pos hA
  have hd (n : ℕ) (hn : n ∈ Finset.Icc 2 C) :=
    envelopeInverse_spec (Finset.mem_Icc.mp hn).1 ⟨hz.le, hz₁.le⟩
  obtain ⟨t, ht, ht'⟩ := Finset.mem_image.mp (Finset.min'_mem A hA)
  rw [hδ, ← ht']
  refine ⟨lt_of_le_of_ne (hd t ht).1.1 ?_, (hd t ht).1.2, ?_⟩
  · intro hzero
    have heq := (hd t ht).2
    rw [← hzero, omegaBound_zero] at heq
    linarith
  · intro n hn e he
    have hle : envelopeInverse t z ≤ envelopeInverse n z := by
      rw [ht']
      exact Finset.min'_le A _ (Finset.mem_image_of_mem _ hn)
    have hel := he.2.trans_le hle
    change omegaBound n e < z
    rw [← (hd n hn).2]
    exact omegaBound_strictMonoOn (Finset.mem_Icc.mp hn).1
      ⟨he.1, hel.le.trans (hd n hn).1.2⟩ (hd n hn).1 hel

theorem mixed_core_exact {C K : ℕ} (hC : 2 ≤ C) (hK : 0 < K) {τ : ℝ}
    (hτ : 0 < τ) (hτ₁ : τ < 1) :
    ∀ {m : ℕ} (hm : 0 < m), m ≤ K → ∀ (p : Fin m → Law C) (t : Fin C),
      (∀ i, 0 < (p i).prob t) → ∀ e H : Fin m → ℝ,
      (∀ i, logLoss (p i) t ≤ e i) →
      (∀ i, H i = 0 ∨ ∃ n ∈ Finset.Icc 2 C, H i ≤ omegaBound n (e i)) →
      (∑ i, e i) < exactCoreCutoff C K τ →
      max (entropy (average hm p)) (∑ i, H i) < τ := by
  have hK₀ : 0 < (K : ℝ) := by exact_mod_cast hK
  have hK₁ : (1 : ℝ) ≤ K := by exact_mod_cast hK
  have hz : 0 < τ/(K : ℝ) := div_pos hτ hK₀
  let δ := exactCoreCutoff C K τ
  have hlow := (exactCoreCutoff_spec hC hK hτ hτ₁).2.2
  intro m hm hmK p label hp e H hle hH he
  have e0 (i : Fin m) : 0 ≤ e i := by
    apply le_trans _ (hle i)
    unfold logLoss
    exact div_nonneg (neg_nonneg.mpr (Real.log_nonpos ((p i).nonneg label)
      ((p i).le_one label))) (Real.log_nonneg (by exact_mod_cast (show 1 ≤ C by omega)))
  have hsum : 0 ≤ ∑ i, e i := Finset.sum_nonneg fun i _ => e0 i
  have hE (i : Fin m) : e i ∈ Set.Ico (0 : ℝ) δ :=
    ⟨e0 i,(Finset.single_le_sum (fun j _ => e0 j) (Finset.mem_univ i)).trans_lt he⟩
  have hh (i : Fin m) : H i < τ/(K : ℝ) := by
    rcases hH i with hzero | ⟨n,hn,hi⟩
    · rw [hzero]; exact hz
    · exact hi.trans_lt (hlow n hn _ (hE i))
  have htK : τ/(K : ℝ) ≤ τ := (div_le_iff₀ hK₀).mpr (by nlinarith)
  haveI : Nonempty (Fin m) := ⟨⟨0,hm⟩⟩
  refine max_lt ((pooledEntropy_le_omega_native hm hC p label hp e hle).trans_lt
    ((hlow C (Finset.mem_Icc.mpr ⟨hC,le_rfl⟩) _ ⟨hsum,he⟩).trans_le htK)) ?_
  calc
    _ < ∑ _i : Fin m, τ/(K : ℝ) :=
      Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty (fun i _ => hh i)
    _ = (m : ℝ)*(τ/(K : ℝ)) := by simp
    _ ≤ (K : ℝ)*(τ/(K : ℝ)) := mul_le_mul_of_nonneg_right (by exact_mod_cast hmK) hz.le
    _ = τ := by field_simp


end
end LearningDynamics

namespace LearningDynamics312
open LearningDynamics
noncomputable section

private theorem log_card_pos {n : ℕ} (hn : 2 ≤ n) : 0 < Real.log (n : ℝ) :=
  Real.log_pos (by exact_mod_cast (show 1 < n by omega))

private def Head.commonLaw {C : ℕ} (h : Head C) : Law C :=
  ⟨h.prob, h.nonneg, h.total⟩

private theorem active_sum {α M : Type*} [AddCommMonoid M] (s : Finset α) (f : α → M) :
    ∑ i : Fin s.card, f ((Fintype.equivFinOfCardEq (Fintype.card_coe s)).symm i).val =
      ∑ j ∈ s, f j := by
  classical
  calc
    _ = ∑ j : s, f j.val := Fintype.sum_equiv
      (Fintype.equivFinOfCardEq (Fintype.card_coe s)).symm _ _ (fun _ => rfl)
    _ = _ := Finset.sum_coe_sort s f

private theorem Head.native_exact {C : ℕ} (h : Head C) (a : Fin C)
    (ha : 0 < h.prob a) :
    h.native = 0 ∨ ∃ n ∈ Finset.Icc 2 C,
      h.native ≤ omegaBound n (h.loss a).toReal := by
  classical
  have ha' : a ∈ h.labels := by
    by_contra hn
    simp [h.supported a hn] at ha
  by_cases hn : 2 ≤ h.labels.card
  · right
    let n := h.labels.card
    let e : Fin n ≃ h.labels := (Fintype.equivFinOfCardEq (Fintype.card_coe h.labels)).symm
    let q : Law n :=
      ⟨fun i => h.prob (e i).val, fun i => h.nonneg _, by
        change (∑ i, h.prob (e i).val) = 1
        rw [active_sum h.labels h.prob, Finset.sum_subset (Finset.subset_univ h.labels)
          (fun b _ hb => h.supported b hb), h.total]⟩
    let t := e.symm ⟨a,ha'⟩
    have hp : q.prob t = h.prob a := by simp [q,t]
    have hEnt : entropy q = h.native := by
      have hraw : entropyRaw q.prob = raw h.prob := by
        change (∑ i, Real.negMulLog (h.prob (e i).val)) = _
        rw [active_sum h.labels (fun b => Real.negMulLog (h.prob b))]
        unfold raw
        exact Finset.sum_subset (Finset.subset_univ h.labels)
          (fun b _ hb => by rw [h.supported b hb, Real.negMulLog_zero])
      simp only [entropy, Head.native, hraw, max_eq_right hn, n]
    have hL : (h.loss a).toReal = logLoss q t := by
      rw [Head.loss, if_neg ha.ne', max_eq_right hn, ENNReal.toReal_ofReal]
      · simp [logLoss,hp,n]
      · exact div_nonneg (neg_nonneg.mpr (Real.log_nonpos ha.le (h.toPrediction.le_one a)))
          (log_card_pos hn).le
    refine ⟨n, Finset.mem_Icc.mpr ⟨hn, by simpa using Finset.card_le_univ h.labels⟩, ?_⟩
    rw [← hEnt, hL]
    exact entropy_le_omega hn q t (hp.symm ▸ ha)
  · left
    have heq : h.labels = {a} := by
      symm
      apply Finset.eq_of_subset_of_card_le (s := {a}) (t := h.labels) (by simpa)
      simp only [Finset.card_singleton]
      omega
    exact (h.native_singleton a heq).1

private theorem Head.common_loss_le {C : ℕ} (hc : 2 ≤ C) (h : Head C) (a : Fin C)
    (ha : 0 < h.prob a) : logLoss h.commonLaw a ≤ (h.loss a).toReal := by
  rw [Head.loss, if_neg ha.ne', ENNReal.toReal_ofReal]
  · have hcard : max 2 h.labels.card ≤ C :=
      max_le hc (by simpa using Finset.card_le_univ h.labels)
    exact div_le_div_of_nonneg_left (neg_nonneg.mpr (Real.log_nonpos ha.le
      (h.toPrediction.le_one a))) (log_card_pos (le_max_left 2 h.labels.card))
      (Real.log_le_log (by positivity) (by exact_mod_cast hcard))
  · exact div_nonneg (neg_nonneg.mpr (Real.log_nonpos ha.le (h.toPrediction.le_one a)))
      (log_card_pos (le_max_left 2 h.labels.card)).le

/-- Pointwise stage of Theorem 3.14, with the same native and common normalizations. -/
theorem Batch.exactCore_of_loss {C K : ℕ} (hc : 2 ≤ C) (hK : 0 < K) {p : ℝ}
    (hp : 0 < p) (hp₁ : p < 1) (b : Batch C) (a : Fin C) (hb : b.active.card ≤ K)
    (hL : b.totalLoss a < ENNReal.ofReal (exactCoreCutoff C K p)) :
    max b.meanEntropy b.uncertainty < ENNReal.ofReal p := by
  classical
  obtain ⟨hδ, hδ₁, _⟩ := exactCoreCutoff_spec hc hK hp hp₁
  have hn : b.active.Nonempty := by
    by_contra h
    have hh : (1 : ℝ≥0∞) < ENNReal.ofReal (exactCoreCutoff C K p) := by
      simpa [Batch.totalLoss, h] using hL
    exact not_lt_of_ge (by simpa using ENNReal.ofReal_le_ofReal hδ₁) hh
  let m := b.active.card
  let e : Fin m ≃ b.active := (Fintype.equivFinOfCardEq (Fintype.card_coe b.active)).symm
  let P (i : Fin m) : Law C := (b.head (e i).val).commonLaw
  let L (i : Fin m) : ℝ := ((b.head (e i).val).loss a).toReal
  let H (i : Fin m) : ℝ := (b.head (e i).val).native
  have hf : ∀ j ∈ b.active, (b.head j).loss a ≠ ⊤ := by
    intro j hj
    have hh : (b.head j).loss a ≤ b.totalLoss a := by
      rw [Batch.totalLoss, if_pos hn]
      exact Finset.single_le_sum (f := fun j => (b.head j).loss a) (fun _ _ => zero_le _) hj
    exact ne_top_of_lt (hh.trans_lt hL)
  have hpos (i : Fin m) : 0 < (b.head (e i).val).prob a := by
    have hne : (b.head (e i).val).prob a ≠ 0 := by
      intro he
      exact hf _ (e i).property (by simp [Head.loss,he])
    exact lt_of_le_of_ne ((b.head (e i).val).nonneg a) hne.symm
  have hsum : (∑ i, L i) < exactCoreCutoff C K p := by
    have hh := ENNReal.toReal_strict_mono ENNReal.ofReal_ne_top hL
    rw [ENNReal.toReal_ofReal hδ.le, Batch.totalLoss, if_pos hn, ENNReal.toReal_sum hf] at hh
    rwa [show (∑ i, L i) = ∑ j ∈ b.active, ((b.head j).loss a).toReal from
      active_sum b.active (fun j => ((b.head j).loss a).toReal)]
  have hm : 0 < m := hn.card_pos
  have hh := mixed_core_exact hc hK hp hp₁ hm hb P a hpos L H
    (fun i => (b.head (e i).val).common_loss_le hc a (hpos i))
    (fun i => (b.head (e i).val).native_exact a (hpos i)) hsum
  have havg : (average hm P).prob = b.mean := by
    funext z
    change (∑ i, (b.head (e i).val).prob z) / (m : ℝ) = b.mean z
    rw [active_sum b.active (fun j => (b.head j).prob z)]
    unfold Batch.mean Batch.w
    rw [← Finset.mul_sum, div_eq_inv_mul]
  rw [max_lt_iff] at hh ⊢
  constructor
  · rw [Batch.meanEntropy, if_pos hn]
    apply (ENNReal.ofReal_lt_ofReal_iff hp).2
    simpa only [entropy, havg, entropyRaw, raw] using hh.1
  · rw [Batch.uncertainty, if_pos hn]
    apply (ENNReal.ofReal_lt_ofReal_iff hp).2
    rw [← active_sum b.active (fun j => (b.head j).native)]
    exact hh.2

/-- Theorem 3.14, second estimate, with the explicit inverse-envelope cutoff. -/
theorem core_exact_loss_bound {X : Type*} [MeasurableSpace X] (μ : Measure X)
    {C K : ℕ} (hc : 2 ≤ C) (hK : 0 < K) {p : ℝ} (hp : 0 < p) (hp₁ : p < 1)
    (truth : X → Fin C) (U : X → Batch C) (hk : ∀ x, (U x).active.card ≤ K)
    (hm : AEMeasurable (fun x => (U x).totalLoss (truth x)) μ) :
    μ {x | ENNReal.ofReal p ≤ max (U x).meanEntropy (U x).uncertainty} ≤
      (∫⁻ x, (U x).totalLoss (truth x) ∂μ) / ENNReal.ofReal (exactCoreCutoff C K p) := by
  have hδ := (exactCoreCutoff_spec hc hK hp hp₁).1
  apply le_trans _ (meas_ge_le_lintegral_div hm (ENNReal.ofReal_pos.mpr hδ).ne'
    ENNReal.ofReal_ne_top)
  apply measure_mono
  intro x hx
  change ENNReal.ofReal (exactCoreCutoff C K p) ≤ (U x).totalLoss (truth x)
  exact le_of_not_gt (fun h => not_lt_of_ge hx
    ((U x).exactCore_of_loss hc hK hp hp₁ (truth x) (hk x) h))

/-- Both estimates of Theorem 3.14, combined as the minimum in equation (7). -/
theorem core_exact_min_bound {X : Type*} [MeasurableSpace X] (μ : Measure X)
    {C K : ℕ} (hc : 2 ≤ C) (hK : 0 < K) {p : ℝ} (hp : 0 < p) (hp₁ : p < 1)
    (truth : X → Fin C) (U : X → Batch C) (hk : ∀ x, (U x).active.card ≤ K)
    (hM : AEMeasurable (fun x => (U x).meanEntropy) μ)
    (hH : AEMeasurable (fun x => (U x).uncertainty) μ)
    (hJ : AEMeasurable (fun x => (U x).disagreement) μ)
    (hL : AEMeasurable (fun x => (U x).totalLoss (truth x)) μ) :
    μ {x | ENNReal.ofReal p ≤ max (U x).meanEntropy (U x).uncertainty} ≤ min
      (((∫⁻ x, (U x).disagreement ∂μ) + (∫⁻ x, (U x).uncertainty ∂μ)) / ENNReal.ofReal p)
      ((∫⁻ x, (U x).totalLoss (truth x) ∂μ) / ENNReal.ofReal (exactCoreCutoff C K p)) :=
  le_min (core_first_bound μ (by omega) U (ENNReal.ofReal_pos.mpr hp).ne'
    ENNReal.ofReal_ne_top hM hH hJ) (core_exact_loss_bound μ hc hK hp hp₁ truth U hk hL)

/-- The final assertion of Theorem 3.14, using the same fixed explicit cutoff. -/
theorem core_exact_expansion {X : Type*} [MeasurableSpace X]
    (μ : Measure X) {C K : ℕ} (hc : 2 ≤ C) (hK : 0 < K) {p : ℝ}
    (hp : 0 < p) (hp₁ : p < 1)
    (truth : X → Fin C) (U : ℕ → X → Batch C)
    (hk : ∀ n x, (U n x).active.card ≤ K)
    (hm : ∀ n, AEMeasurable (fun x => (U n x).totalLoss (truth x)) μ)
    (hs : Tendsto (fun n => ∫⁻ x, (U n x).totalLoss (truth x) ∂μ) atTop (𝓝 0)) :
    Tendsto (fun n =>
      μ {x | ENNReal.ofReal p ≤ max (U n x).meanEntropy (U n x).uncertainty}) atTop (𝓝 0) := by
  have hδ := (exactCoreCutoff_spec hc hK hp hp₁).1
  have h := (ENNReal.continuous_div_const (ENNReal.ofReal (exactCoreCutoff C K p))
    (ENNReal.ofReal_pos.mpr hδ).ne').continuousAt (x := (0 : ℝ≥0∞))
  have ht : Tendsto (fun n =>
      (∫⁻ x, (U n x).totalLoss (truth x) ∂μ) / ENNReal.ofReal (exactCoreCutoff C K p))
      atTop (𝓝 0) := by simpa using h.tendsto.comp hs
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds ht
    (fun n => zero_le _) (fun n => core_exact_loss_bound μ hc hK hp hp₁ truth (U n) (hk n) (hm n))

end
end LearningDynamics312

#print axioms LearningDynamics.exactCoreCutoff_spec
#print axioms LearningDynamics312.core_exact_min_bound
#print axioms LearningDynamics312.core_exact_expansion
