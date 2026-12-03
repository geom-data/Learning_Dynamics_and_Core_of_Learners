import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.OuterMeasure.BorelCantelli

open scoped ENNReal BigOperators Topology
open Filter MeasureTheory Set
namespace LearningDynamics312

private theorem syncOn (H J : ℕ → ℝ≥0∞) (s : Set ℕ)
    (seed : ∃ n, n ∈ s)
    (next : ∀ n ∈ s, ∃ m ∈ s, n < m ∧ H m ≤ H n ∧ J m ≤ J n) :
    ∃ σ : ℕ → ℕ, StrictMono σ ∧ Antitone (H ∘ σ) ∧ Antitone (J ∘ σ) := by
  classical
  let f : {n // n ∈ s} → {n // n ∈ s} := fun n =>
    ⟨(next n n.property).choose, (next n n.property).choose_spec.1⟩
  let g : ℕ → {n // n ∈ s} := fun n => Nat.recOn n ⟨seed.choose, seed.choose_spec⟩ (fun _ a => f a)
  refine ⟨fun n => (g n).val, strictMono_nat_of_lt_succ ?_, antitone_nat_of_succ_le ?_,
    antitone_nat_of_succ_le ?_⟩
  · intro n
    exact (next (g n).val (g n).property).choose_spec.2.1
  · intro n
    exact (next (g n).val (g n).property).choose_spec.2.2.1
  · intro n
    exact (next (g n).val (g n).property).choose_spec.2.2.2

/-- Simultaneous extraction, including the case when one diagnostic hits zero. -/
theorem synchronized_subsequence (H J : ℕ → ℝ≥0∞)
    (hH : Tendsto H atTop (𝓝 0)) (hJ : Tendsto J atTop (𝓝 0))
    (hzero : ∀ᶠ n in atTop, H n = 0 → J n = 0) :
    ∃ σ : ℕ → ℕ, StrictMono σ ∧ Antitone (H ∘ σ) ∧ Antitone (J ∘ σ) ∧
      Tendsto (H ∘ σ) atTop (𝓝 0) ∧ Tendsto (J ∘ σ) atTop (𝓝 0) := by
  have h : ∃ σ : ℕ → ℕ, StrictMono σ ∧ Antitone (H ∘ σ) ∧ Antitone (J ∘ σ) := by
    have eventually_lt (f : ℕ → ℝ≥0∞) (hf : Tendsto f atTop (𝓝 0))
        (a : ℝ≥0∞) (ha : 0 < a) : ∀ᶠ n in atTop, f n < a :=
      (tendsto_order.mp hf).2 a ha
    rcases eventually_atTop.mp hzero with ⟨N, hN⟩
    by_cases hH0 : ∀ n, ∃ m, n ≤ m ∧ H m = 0
    · apply syncOn H J {n | N ≤ n ∧ H n = 0}
      · exact hH0 N
      · intro n hn
        obtain ⟨m, hnm, hm⟩ := hH0 (n+1)
        have hNm : N ≤ m := hn.1.trans (Nat.le_trans (Nat.le_succ n) hnm)
        exact ⟨m, ⟨hNm, hm⟩, hnm, le_of_eq (hm.trans hn.2.symm),
          le_of_eq ((hN m hNm hm).trans (hN n hn.1 hn.2).symm)⟩
    · push_neg at hH0
      obtain ⟨NH, hNH⟩ := hH0
      by_cases hJ0 : ∀ n, ∃ m, n ≤ m ∧ J m = 0
      · apply syncOn H J {n | NH ≤ n ∧ J n = 0}
        · exact hJ0 NH
        · intro n hn
          have hpos : 0 < H n := bot_lt_iff_ne_bot.mpr (hNH n hn.1)
          obtain ⟨Q,hQ⟩ := eventually_atTop.mp (eventually_lt H hH (H n) hpos)
          obtain ⟨m,hm,hm0⟩ := hJ0 (max (n+1) Q)
          have hn' : n+1 ≤ m := (le_max_left _ _).trans hm
          exact ⟨m, ⟨hn.1.trans (Nat.le_trans (Nat.le_succ n) hn'), hm0⟩, hn',
            (hQ m ((le_max_right _ _).trans hm)).le, le_of_eq (hm0.trans hn.2.symm)⟩
      · push_neg at hJ0
        obtain ⟨NJ, hNJ⟩ := hJ0
        apply syncOn H J {n | max NH NJ ≤ n}
        · exact ⟨max NH NJ, show max NH NJ ≤ max NH NJ from le_rfl⟩
        · intro n hn
          have hpos : 0 < H n := bot_lt_iff_ne_bot.mpr (hNH n ((le_max_left _ _).trans hn))
          have jpos : 0 < J n := bot_lt_iff_ne_bot.mpr (hNJ n ((le_max_right _ _).trans hn))
          obtain ⟨Q, hQ⟩ := eventually_atTop.mp
            ((eventually_lt H hH (H n) hpos).and (eventually_lt J hJ (J n) jpos))
          let m := max (n+1) Q
          have hn' : n+1 ≤ m := le_max_left _ _
          have hq : Q ≤ m := le_max_right _ _
          exact ⟨m, hn.trans (Nat.le_trans (Nat.le_succ n) hn'), hn',
            (hQ m hq).1.le, (hQ m hq).2.le⟩
  obtain ⟨σ,hσ,hHa,hJa⟩ := h
  exact ⟨σ,hσ,hHa,hJa,hH.comp hσ.tendsto_atTop,hJ.comp hσ.tendsto_atTop⟩

/-- Integrate an arbitrarily small uniform additive error plus a finite multiple of the loss. -/
theorem tends_zero_of_affine_bound {X : Type*} [MeasurableSpace X]
    (μ : Measure X) [IsFiniteMeasure μ] (D L : ℕ → X → ℝ≥0∞)
    (hL : Tendsto (fun n => ∫⁻ x, L n x ∂μ) atTop (𝓝 0))
    (bound : ∀ ε : ℝ≥0∞, 0 < ε → ∃ B : ℝ≥0∞, B ≠ ∞ ∧
      ∀ n x, D n x ≤ ε + B * L n x) :
    Tendsto (fun n => ∫⁻ x, D n x ∂μ) atTop (𝓝 0) := by
  apply tendsto_order.mpr
  refine ⟨fun a ha => (not_lt_of_ge bot_le ha).elim, ?_⟩
  intro a ha
  let M : ℝ≥0∞ := μ univ
  have hM : M ≠ ∞ := measure_ne_top μ _
  obtain ⟨ε, hε, heM⟩ : ∃ ε : ℝ≥0∞, 0 < ε ∧ ε * M < a := by
    obtain ⟨c, hc, hca⟩ := exists_between ha
    have h1 : (1 : ℝ≥0∞) + M ≠ ⊤ := ENNReal.add_ne_top.mpr ⟨ENNReal.one_ne_top, hM⟩
    have h0 : (1 : ℝ≥0∞) + M ≠ 0 := by simp
    have hmul : c / (1 + M) * (1 + M) = c := ENNReal.div_mul_cancel h0 h1
    have hpos : 0 < c / (1 + M) := by
      by_contra! hz
      have z : c / (1 + M) = 0 := le_antisymm hz (zero_le _)
      simp [z] at hmul
      exact hc.ne' hmul.symm
    refine ⟨c / (1 + M), hpos, lt_of_le_of_lt ?_ hca⟩
    calc
      c / (1 + M) * M ≤ c / (1 + M) * (1 + M) :=
        mul_le_mul_left' (show M ≤ 1 + M from le_add_self) _
      _ = c := hmul
  obtain ⟨B,hB,hb⟩ := bound ε hε
  have hC : Tendsto (fun n => B * (∫⁻ x, L n x ∂μ)) atTop (𝓝 0) := by
    simpa using ((ENNReal.continuous_const_mul hB).continuousAt (x := (0 : ℝ≥0∞))).tendsto.comp hL
  have ht : Tendsto (fun n => ε*M + B*(∫⁻ x, L n x ∂μ)) atTop (𝓝 (ε*M)) := by
    simpa using tendsto_const_nhds.add hC
  filter_upwards [(tendsto_order.mp ht).2 a heM] with n hn
  apply lt_of_le_of_lt _ hn
  calc
    (∫⁻ x, D n x ∂μ) ≤ ∫⁻ x, ε + B * L n x ∂μ := lintegral_mono (hb n)
    _ = ε * M + B * (∫⁻ x, L n x ∂μ) := by
      rw [lintegral_add_left measurable_const, lintegral_const, lintegral_const_mul' _ _ hB]

end LearningDynamics312

namespace LearningDynamics312
open Real

/-- A probability vector on the common finite label space. -/
structure Prediction (C : ℕ) where
  prob : Fin C → ℝ
  nonneg : ∀ a, 0 ≤ prob a
  total : ∑ a, prob a = 1

theorem Prediction.le_one {C} (p : Prediction C) (a : Fin C) : p.prob a ≤ 1 := by
  rw [← p.total]
  exact Finset.single_le_sum (fun b _ => p.nonneg b) (Finset.mem_univ a)

noncomputable def raw {C : ℕ} (p : Fin C → ℝ) : ℝ := ∑ a, negMulLog (p a)

lemma raw_nonneg {C} (p : Prediction C) : 0 ≤ raw p.prob :=
  Finset.sum_nonneg fun a _ => negMulLog_nonneg (p.nonneg a) (p.le_one a)

private lemma term_le_one {q : ℝ} (hq : 0 ≤ q) : negMulLog q ≤ 1 := by
  by_cases h0 : q = 0
  · simp [h0]
  have h : 0 < q := lt_of_le_of_ne hq (Ne.symm h0)
  have h' := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (inv_pos.mpr h)) hq
  rw [log_inv, mul_sub, mul_inv_cancel₀ h0, mul_one] at h'
  unfold negMulLog
  nlinarith

lemma raw_le {C} (p : Prediction C) : raw p.prob ≤ (C : ℝ) := by
  calc
    raw p.prob ≤ ∑ _a : Fin C, (1 : ℝ) :=
      Finset.sum_le_sum fun a _ => term_le_one (p.nonneg a)
    _ = _ := by simp

noncomputable def atom {C : ℕ} (a : Fin C) (b : Fin C) : ℝ := if b = a then 1 else 0

lemma raw_atom {C} (a : Fin C) : raw (atom a) = 0 := by
  unfold raw
  apply Finset.sum_eq_zero
  intro b _
  by_cases h : b = a <;> simp [atom, h]

lemma continuous_raw (C : ℕ) : Continuous (@raw C) := by
  unfold raw
  fun_prop

lemma coord_close {C} (p : Prediction C) (a : Fin C) {r : ℝ}
    (ha : 1 - p.prob a < r) (b : Fin C) : |p.prob b - atom a b| < r := by
  by_cases hb : b = a
  · subst b
    simpa [atom, abs_of_nonpos (sub_nonpos.mpr (p.le_one a))] using ha
  · have h : p.prob a + p.prob b ≤ 1 := by
      rw [← p.total]
      have h2 : ∑ z ∈ ({a,b} : Finset (Fin C)), p.prob z ≤ ∑ z, p.prob z :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun z _ _ => p.nonneg z
      simpa [Finset.sum_insert, Ne.symm hb] using h2
    simp only [atom, hb, if_false, sub_zero, abs_of_nonneg (p.nonneg b)]
    linarith

lemma uniformly_small_raw {C} {e : ℝ} (he : 0 < e) :
    ∃ r > 0, ∀ (p : Prediction C) (a : Fin C), 1 - p.prob a < r → raw p.prob < e := by
  have h : ∀ a : Fin C, ∃ r > 0, ∀ p : Fin C → ℝ, dist p (atom a) < r → dist (raw p) 0 < e := by
    intro a
    have ha := Metric.continuousAt_iff.mp ((continuous_raw C).continuousAt (x := atom a)) e he
    simpa [raw_atom] using ha
  choose r hr hp using h
  by_cases hn : (Finset.univ : Finset (Fin C)).Nonempty
  · obtain ⟨a₀, _, hda⟩ := Finset.exists_min_image Finset.univ r hn
    let d := r a₀
    have hd : 0 < d := hr a₀
    refine ⟨d, hd, fun p a hclose => ?_⟩
    have hdist : dist p.prob (atom a) < r a := by
      apply (dist_pi_lt_iff (hr a)).2
      intro b
      rw [Real.dist_eq]
      exact (coord_close p a hclose b).trans_le (hda a (Finset.mem_univ a))
    have hh := hp a p.prob hdist
    simpa [Real.dist_eq, abs_of_nonneg (raw_nonneg p)] using hh
  · refine ⟨1, zero_lt_one, fun _ a _ => ?_⟩
    exact (hn ⟨a, Finset.mem_univ a⟩).elim


/-- Native label set, embedded by zero extension in the common labels. -/
structure Head (C : ℕ) extends Prediction C where
  labels : Finset (Fin C)
  supported : ∀ a ∉ labels, prob a = 0

noncomputable def Head.native {C} (h : Head C) : ℝ :=
  raw h.prob / log (max 2 h.labels.card : ℕ)

noncomputable def Head.loss {C} (h : Head C) (a : Fin C) : ℝ≥0∞ :=
  if h.prob a = 0 then ⊤ else ENNReal.ofReal (-log (h.prob a) / log (max 2 h.labels.card : ℕ))

private lemma denom {C} (h : Head C) : 0 < log (max 2 h.labels.card : ℕ) := by
  apply log_pos
  exact_mod_cast (lt_of_lt_of_le (by decide : 1 < 2) (le_max_left 2 h.labels.card))

lemma Head.missing_infinite {C} (h : Head C) {a : Fin C} (ha : a ∉ h.labels) :
    h.loss a = ⊤ := by simp [Head.loss, h.supported a ha]

lemma Head.native_singleton {C} (h : Head C) (a : Fin C) (ha : h.labels = {a}) :
    h.native = 0 ∧ h.loss a = 0 := by
  have hP : h.prob = atom a := by
    have ht := h.total
    have hs (b : Fin C) (hb : b ≠ a) : h.prob b = 0 :=
      h.supported b (by simpa [ha] using hb)
    have hsum : ∑ b, h.prob b = h.prob a := by
      apply Finset.sum_eq_single a
      · exact fun b _ hb => hs b hb
      · simp
    have ha1 : h.prob a = 1 := hsum.symm.trans ht
    funext b
    by_cases hb : b = a
    · subst b; simp [atom, ha1]
    · simp [atom, hb, hs b hb]
  simp [Head.native, Head.loss, hP, raw_atom, atom]

lemma Head.native_nonneg {C} (h : Head C) : 0 ≤ h.native :=
  div_nonneg (raw_nonneg h.toPrediction) (denom h).le

lemma Head.native_le_div {C} (h : Head C) : h.native ≤ raw h.prob / log 2 := by
  have hh : log 2 ≤ log (max 2 h.labels.card : ℕ) :=
    log_le_log (by norm_num) (by exact_mod_cast le_max_left 2 h.labels.card)
  exact div_le_div_of_nonneg_left (raw_nonneg h.toPrediction) (log_pos (by norm_num)) hh

lemma Head.true_prob_of_small_loss {C} (h : Head C) (a : Fin C) {δ : ℝ}
    (hδ : 0 < δ) (hl : h.loss a < ENNReal.ofReal δ) :
    1 - h.prob a < log (max 2 C : ℕ) * δ := by
  have hz : h.prob a ≠ 0 := by
    intro hz
    simp [Head.loss, hz] at hl
  have hn : 0 < h.prob a := lt_of_le_of_ne (h.nonneg a) (Ne.symm hz)
  have hreal : -log (h.prob a) / log (max 2 h.labels.card : ℕ) < δ := by
    apply (ENNReal.ofReal_lt_ofReal_iff hδ).mp
    simpa [Head.loss, hz] using hl
  have hd : log (max 2 h.labels.card : ℕ) ≤ log (max 2 C : ℕ) := by
    apply log_le_log (lt_trans zero_lt_one (by exact_mod_cast
      (lt_of_lt_of_le (by decide : 1 < 2) (le_max_left 2 h.labels.card))))
    exact_mod_cast max_le_max le_rfl (by simpa using Finset.card_le_univ h.labels)
  have hlog := log_le_sub_one_of_pos hn
  have hmul := (div_lt_iff₀ (denom h)).mp hreal
  have hd' := mul_le_mul_of_nonneg_right hd hδ.le
  nlinarith

lemma Head.atom_of_zero_native_of_finite {C} (h : Head C) (a : Fin C)
    (he : h.native = 0) (hl : h.loss a < ⊤) : h.prob = atom a := by
  have h0 : raw h.prob = 0 := (div_eq_zero_iff.mp he).resolve_right (denom h).ne'
  have ha : 0 < h.prob a := by
    rcases (h.nonneg a).lt_or_eq with haf | haf
    · exact haf
    · simp [Head.loss, ← haf] at hl
  have ha' : h.prob a = 1 := by
    by_contra hh
    have hlt : h.prob a < 1 := lt_of_le_of_ne (h.toPrediction.le_one a) hh
    have hp : 0 < negMulLog (h.prob a) :=
      mul_pos_of_neg_of_neg (neg_lt_zero.mpr ha) (log_neg ha hlt)
    have hle : negMulLog (h.prob a) ≤ raw h.prob :=
      Finset.single_le_sum (fun b _ => negMulLog_nonneg (h.nonneg b)
        (h.toPrediction.le_one b)) (Finset.mem_univ a)
    linarith
  funext b
  by_cases hb : b = a
  · subst b; simp [ha', atom]
  · have hz : h.prob b = 0 := by
      by_contra hn
      have hp : 0 < h.prob b := lt_of_le_of_ne (h.nonneg b) (Ne.symm hn)
      have hc := coord_close h.toPrediction a (r := h.prob b) (by linarith) b
      simp [atom, hb, abs_of_nonneg (h.nonneg b)] at hc
    simp [atom, hb, hz]

end LearningDynamics312

namespace LearningDynamics312
open Real

/-- At a data point, retain exactly the indices of covering heads. -/
structure Batch (C : ℕ) where
  active : Finset ℕ
  head : ℕ → Head C

noncomputable def Batch.w {C} (b : Batch C) : ℝ := (b.active.card : ℝ)⁻¹
noncomputable def Batch.mean {C} (b : Batch C) (a : Fin C) : ℝ :=
  ∑ i ∈ b.active, b.w * (b.head i).prob a

lemma Batch.sum_w {C} (b : Batch C) (hn : b.active.Nonempty) :
    ∑ _i ∈ b.active, b.w = 1 := by
  simp only [Finset.sum_const, nsmul_eq_mul, Batch.w]
  exact mul_inv_cancel₀ (by exact_mod_cast hn.card_ne_zero)

lemma Batch.w_nonneg {C} (b : Batch C) : 0 ≤ b.w := inv_nonneg.mpr (Nat.cast_nonneg _)

noncomputable def Batch.meanPred {C} (b : Batch C) (hn : b.active.Nonempty) :
    Prediction C where
  prob := b.mean
  nonneg := fun a => Finset.sum_nonneg fun i _ => mul_nonneg b.w_nonneg ((b.head i).nonneg a)
  total := by
    unfold Batch.mean
    rw [Finset.sum_comm]
    have ht (i : ℕ) : (∑ a, (b.head i).prob a) = 1 := (b.head i).total
    calc
      ∑ i ∈ b.active, ∑ a, b.w * (b.head i).prob a =
          ∑ _i ∈ b.active, b.w := by
        apply Finset.sum_congr rfl
        intro i _
        rw [← Finset.mul_sum, ht, mul_one]
      _ = 1 := b.sum_w hn

noncomputable def Batch.uncertainty {C} (b : Batch C) : ℝ≥0∞ :=
  if b.active.Nonempty then ENNReal.ofReal (∑ i ∈ b.active, (b.head i).native) else 1

noncomputable def Batch.disagreement {C} (b : Batch C) : ℝ≥0∞ :=
  if b.active.Nonempty then
    ENNReal.ofReal ((raw b.mean - ∑ i ∈ b.active, b.w * raw (b.head i).prob) / log (C : ℝ))
  else 0

noncomputable def Batch.totalLoss {C} (b : Batch C) (a : Fin C) : ℝ≥0∞ :=
  if b.active.Nonempty then ∑ i ∈ b.active, (b.head i).loss a else 1

/-- The pooled common-label entropy, with value one outside the covered domain. -/
noncomputable def Batch.meanEntropy {C} (b : Batch C) : ℝ≥0∞ :=
  if b.active.Nonempty then ENNReal.ofReal (raw b.mean / Real.log (C : ℝ)) else 1

lemma Batch.js_raw_nonneg {C} (b : Batch C) (hn : b.active.Nonempty) :
    0 ≤ raw b.mean - ∑ i ∈ b.active, b.w * raw (b.head i).prob := by
  apply sub_nonneg.mpr
  unfold raw
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_le_sum
  intro a _
  unfold Batch.mean
  simpa only [smul_eq_mul] using
    concaveOn_negMulLog.le_map_sum (t := b.active) (w := fun _ => b.w)
      (p := fun i => (b.head i).prob a) (fun _ _ => b.w_nonneg) (b.sum_w hn)
      (fun i _ => (b.head i).nonneg a)

lemma Batch.js_le_of_raw_le {C} (b : Batch C) (hn : b.active.Nonempty) {u : ℝ}
    (hc : 1 < C) (hu : raw b.mean ≤ u) : b.disagreement ≤ ENNReal.ofReal (u / log (C : ℝ)) := by
  have hs : 0 ≤ ∑ i ∈ b.active, b.w * raw (b.head i).prob :=
    Finset.sum_nonneg fun i _ => mul_nonneg b.w_nonneg (raw_nonneg (b.head i).toPrediction)
  rw [Batch.disagreement, if_pos hn]
  exact ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right
    ((sub_le_self _ hs).trans hu) (log_pos (by exact_mod_cast hc)).le)

lemma Batch.zero_uncertainty_imp_zero_js {C} (b : Batch C) (a : Fin C)
    (hf : b.totalLoss a < ⊤) (hu : b.uncertainty = 0) : b.disagreement = 0 := by
  have hn : b.active.Nonempty := by
    by_contra h
    simp [Batch.uncertainty, h] at hu
  have hs : ∑ i ∈ b.active, (b.head i).native = 0 := by
    have hp : 0 ≤ ∑ i ∈ b.active, (b.head i).native :=
      Finset.sum_nonneg fun i _ => (b.head i).native_nonneg
    have hh := ENNReal.ofReal_eq_zero.mp (by simpa [Batch.uncertainty, hn] using hu :
      ENNReal.ofReal (∑ i ∈ b.active, (b.head i).native) = 0)
    linarith
  have hs' : ∀ i ∈ b.active, (b.head i).prob = atom a := by
    intro i hi
    apply (b.head i).atom_of_zero_native_of_finite a
    · have hle : (b.head i).native ≤ ∑ j ∈ b.active, (b.head j).native :=
        Finset.single_le_sum (fun j _ => (b.head j).native_nonneg) hi
      linarith [(b.head i).native_nonneg]
    · have hle : (b.head i).loss a ≤ ∑ j ∈ b.active, (b.head j).loss a :=
        Finset.single_le_sum (f := fun j => (b.head j).loss a) (fun _ _ => zero_le _) hi
      exact hle.trans_lt (by simpa [Batch.totalLoss, hn] using hf)
  have hm : b.mean = atom a := by
    funext z
    unfold Batch.mean
    rw [Finset.sum_congr rfl (fun i hi => by rw [hs' i hi]), ← Finset.sum_mul, b.sum_w hn, one_mul]
  have hz : ∑ i ∈ b.active, b.w * raw (b.head i).prob = 0 :=
    Finset.sum_eq_zero fun i hi => by rw [hs' i hi, raw_atom, mul_zero]
  simp [Batch.disagreement, hn, hm, hz, raw_atom]

lemma Batch.mean_close {C} (b : Batch C) (hn : b.active.Nonempty) (a : Fin C)
    {d : ℝ} (hd : ∀ i ∈ b.active, 1 - (b.head i).prob a < d) :
    1 - b.mean a < d := by
  have hl : 0 < b.w := inv_pos.mpr (by exact_mod_cast hn.card_pos)
  have hv : (∑ i ∈ b.active, b.w * (1 - (b.head i).prob a)) <
      ∑ i ∈ b.active, b.w * d :=
    Finset.sum_lt_sum_of_nonempty hn (fun i hi => mul_lt_mul_of_pos_left (hd i hi) hl)
  simp_rw [mul_sub, mul_one, Finset.sum_sub_distrib] at hv
  rw [show (∑ i ∈ b.active, b.w * (b.head i).prob a) = b.mean a from rfl,
    ← Finset.sum_mul, b.sum_w hn, one_mul] at hv
  exact hv

/-- A common finite ceiling, independent of head label sets. -/
noncomputable def ceiling (C K : ℕ) : ℝ := 1 + (K + 1 : ℝ) * ((C : ℝ) / log 2)

lemma Batch.ceiling_bound {C K} (b : Batch C) (hc : 1 < C) (hk : b.active.card ≤ K) :
    b.uncertainty ≤ ENNReal.ofReal (ceiling C K) ∧
    b.disagreement ≤ ENNReal.ofReal (ceiling C K) := by
  have hlog : 0 < log 2 := log_pos (by norm_num)
  have hcn : 0 ≤ (C : ℝ) / log 2 := div_nonneg (Nat.cast_nonneg _) hlog.le
  have hK : (b.active.card : ℝ) ≤ K := by exact_mod_cast hk
  have hm : 1 ≤ ceiling C K := by
    unfold ceiling
    linarith [mul_nonneg (by positivity : 0 ≤ (K + 1 : ℝ)) hcn]
  by_cases hn : b.active.Nonempty
  · constructor
    · rw [Batch.uncertainty, if_pos hn]
      apply ENNReal.ofReal_le_ofReal
      calc
        ∑ i ∈ b.active, (b.head i).native ≤ ∑ _i ∈ b.active, (C : ℝ) / log 2 :=
          Finset.sum_le_sum fun i _ => (b.head i).native_le_div.trans
            (div_le_div_of_nonneg_right (raw_le (b.head i).toPrediction) hlog.le)
        _ ≤ ceiling C K := by
          simp only [Finset.sum_const, nsmul_eq_mul, ceiling]
          nlinarith [mul_le_mul_of_nonneg_right hK hcn]
    · apply (b.js_le_of_raw_le hn hc (raw_le (b.meanPred hn))).trans
      apply ENNReal.ofReal_le_ofReal
      have hd : log 2 ≤ log (C : ℝ) :=
        log_le_log (by norm_num) (by exact_mod_cast hc)
      exact (div_le_div_of_nonneg_left (Nat.cast_nonneg _) hlog hd).trans (by
        unfold ceiling
        nlinarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) K) hcn])
  · constructor
    · simpa [Batch.uncertainty, hn] using ENNReal.ofReal_le_ofReal hm
    · simp [Batch.disagreement, hn]

/-- The uniform small-loss step for native entropy, common JS, and the pooled entropy. -/
lemma jointly_small (C K : ℕ) (hc : 1 < C) {e : ℝ} (he : 0 < e) :
    ∃ δ : ℝ, 0 < δ ∧ δ ≤ 1 ∧ ∀ (b : Batch C) (a : Fin C), b.active.card ≤ K →
      b.totalLoss a < ENNReal.ofReal δ →
      b.uncertainty ≤ ENNReal.ofReal e ∧ b.disagreement ≤ ENNReal.ofReal e ∧
        b.meanEntropy ≤ ENNReal.ofReal e := by
  let u : ℝ := e * log 2 / (K + 1 : ℝ)
  have hu : 0 < u := by unfold u; exact div_pos (mul_pos he (log_pos (by norm_num))) (by positivity)
  obtain ⟨r, hr, hsmall⟩ := uniformly_small_raw (C := C) hu
  let A : ℝ := log (max 2 C : ℕ)
  have hA : 0 < A := log_pos (by exact_mod_cast
    (lt_of_lt_of_le (by decide : 1 < 2) (le_max_left 2 C)))
  let δ := min 1 (r / A)
  have hδ : 0 < δ := lt_min zero_lt_one (div_pos hr hA)
  have hδ1 : δ ≤ 1 := min_le_left _ _
  refine ⟨δ, hδ, hδ1, fun b a hk hL => ?_⟩
  have hn : b.active.Nonempty := by
    by_contra h
    have hl : (1 : ℝ≥0∞) < ENNReal.ofReal δ := by simpa [Batch.totalLoss, h] using hL
    exact (not_lt_of_ge (by simpa using ENNReal.ofReal_le_ofReal hδ1)) hl
  have hc' : ∀ i ∈ b.active, 1 - (b.head i).prob a < r := by
    intro i hi
    have hle : (b.head i).loss a ≤ b.totalLoss a := by
      rw [Batch.totalLoss, if_pos hn]
      exact Finset.single_le_sum (f := fun j => (b.head j).loss a) (fun _ _ => zero_le _) hi
    have hh := (b.head i).true_prob_of_small_loss a hδ (hle.trans_lt hL)
    have hr' : δ * A ≤ r := (le_div_iff₀ hA).mp (min_le_right _ _)
    linarith
  have hlog : 0 < log 2 := log_pos (by norm_num)
  have hu' : u / log 2 = e / (K + 1 : ℝ) := by
    unfold u
    field_simp
  have hK : (b.active.card : ℝ) ≤ K := by exact_mod_cast hk
  constructor
  · rw [Batch.uncertainty, if_pos hn]
    apply ENNReal.ofReal_le_ofReal
    calc
      ∑ i ∈ b.active, (b.head i).native ≤ ∑ _i ∈ b.active, u / log 2 :=
        Finset.sum_le_sum fun i hi => (b.head i).native_le_div.trans
          (div_le_div_of_nonneg_right (hsmall (b.head i).toPrediction a (hc' i hi)).le hlog.le)
      _ ≤ e := by
        simp only [Finset.sum_const, nsmul_eq_mul, hu']
        rw [← mul_div_assoc]
        apply (div_le_iff₀ (by positivity : 0 < (K + 1 : ℝ))).2
        nlinarith [mul_le_mul_of_nonneg_right hK he.le]
  · have hraw := (hsmall (b.meanPred hn) a (b.mean_close hn a hc')).le
    have hd : log 2 ≤ log (C : ℝ) :=
      log_le_log (by norm_num) (by exact_mod_cast hc)
    have he' : u / log (C : ℝ) ≤ e := by
      calc
        u / log (C : ℝ) ≤ u / log 2 := div_le_div_of_nonneg_left hu.le hlog hd
        _ = e / (K + 1 : ℝ) := hu'
        _ ≤ e / 1 := div_le_div_of_nonneg_left he.le zero_lt_one
          (by linarith [Nat.cast_nonneg (α := ℝ) K])
        _ = e := div_one e
    refine ⟨(b.js_le_of_raw_le hn hc hraw).trans (ENNReal.ofReal_le_ofReal he'), ?_⟩
    rw [Batch.meanEntropy, if_pos hn]
    exact ENNReal.ofReal_le_ofReal
      ((div_le_div_of_nonneg_right hraw (log_pos (by exact_mod_cast hc)).le).trans he')

end LearningDynamics312

namespace LearningDynamics312

lemma affine_bound (C K : ℕ) (hc : 1 < C) (ε : ℝ≥0∞) (he : 0 < ε) :
    ∃ B : ℝ≥0∞, B ≠ ⊤ ∧ ∀ (b : Batch C) (a : Fin C), b.active.card ≤ K →
      b.uncertainty ≤ ε + B * b.totalLoss a ∧ b.disagreement ≤ ε + B * b.totalLoss a := by
  obtain ⟨e, hpos, hle⟩ : ∃ e : ℝ, 0 < e ∧ ENNReal.ofReal e ≤ ε := by
    by_cases ht : ε = ⊤
    · exact ⟨1, zero_lt_one, ht ▸ le_top⟩
    · exact ⟨ε.toReal, ENNReal.toReal_pos he.ne' ht, (ENNReal.ofReal_toReal ht).le⟩
  obtain ⟨δ, hδ, _, hsmall⟩ := jointly_small C K hc hpos
  let A := ENNReal.ofReal (ceiling C K)
  let d := ENNReal.ofReal δ
  have hd : d ≠ 0 := (ENNReal.ofReal_pos.mpr hδ).ne'
  refine ⟨A/d, ENNReal.div_ne_top ENNReal.ofReal_ne_top hd, fun b a hb => ?_⟩
  by_cases h : b.totalLoss a < d
  · have hh := hsmall b a hb h
    have he' : ENNReal.ofReal e ≤ ε + A / d * b.totalLoss a :=
      hle.trans le_self_add
    exact ⟨hh.1.trans he', hh.2.1.trans he'⟩
  · have hmass : A ≤ ε + A/d * b.totalLoss a := by
      calc
        A = A/d * d := (ENNReal.div_mul_cancel hd ENNReal.ofReal_ne_top).symm
        _ ≤ A/d * b.totalLoss a := mul_le_mul_left' (le_of_not_gt h) _
        _ ≤ _ := le_add_self
    have hh := b.ceiling_bound hc hb
    exact ⟨hh.1.trans hmass, hh.2.trans hmass⟩

/-- Theorem 3.12: loss, native entropy and common-label JS are integrated as
nonnegative functions. Each stage may have different heads and active domains. -/
theorem mixed_label_law {X : Type*} [MeasurableSpace X]
    (μ : Measure X) [IsFiniteMeasure μ] {C K : ℕ} (hc : 1 < C)
    (truth : X → Fin C) (U : ℕ → X → Batch C)
    (hK : ∀ n x, (U n x).active.card ≤ K)
    (hmL : ∀ n, AEMeasurable (fun x => (U n x).totalLoss (truth x)) μ)
    (hmH : ∀ n, AEMeasurable (fun x => (U n x).uncertainty) μ)
    (hmJ : ∀ n, AEMeasurable (fun x => (U n x).disagreement) μ)
    (hsuccess : Tendsto (fun n => ∫⁻ x, (U n x).totalLoss (truth x) ∂μ) atTop (𝓝 0)) :
    let H := fun n => ∫⁻ x, (U n x).uncertainty ∂μ
    let J := fun n => ∫⁻ x, (U n x).disagreement ∂μ
    Tendsto H atTop (𝓝 0) ∧ Tendsto J atTop (𝓝 0) ∧
      ∃ σ : ℕ → ℕ, StrictMono σ ∧ Antitone (H ∘ σ) ∧ Antitone (J ∘ σ) ∧
        Tendsto (H ∘ σ) atTop (𝓝 0) ∧ Tendsto (J ∘ σ) atTop (𝓝 0) := by
  intro H J
  let L := fun n x => (U n x).totalLoss (truth x)
  have hH : Tendsto H atTop (𝓝 0) := by
    apply tends_zero_of_affine_bound μ (fun n x => (U n x).uncertainty) L hsuccess
    intro ε he
    obtain ⟨B,hB,hb⟩ := affine_bound C K hc ε he
    exact ⟨B,hB,fun n x => (hb (U n x) (truth x) (hK n x)).1⟩
  have hJ : Tendsto J atTop (𝓝 0) := by
    apply tends_zero_of_affine_bound μ (fun n x => (U n x).disagreement) L hsuccess
    intro ε he
    obtain ⟨B,hB,hb⟩ := affine_bound C K hc ε he
    exact ⟨B,hB,fun n x => (hb (U n x) (truth x) (hK n x)).2⟩
  have hz : ∀ᶠ n in atTop, H n = 0 → J n = 0 := by
    filter_upwards [(tendsto_order.mp hsuccess).2 ⊤ ENNReal.zero_lt_top] with n hn hh
    apply (lintegral_eq_zero_iff' (hmJ n)).2
    filter_upwards [ae_lt_top' (hmL n) hn.ne, (lintegral_eq_zero_iff' (hmH n)).mp hh]
      with x hx hHx
    exact (U n x).zero_uncertainty_imp_zero_js (truth x) hx hHx
  exact ⟨hH,hJ,synchronized_subsequence H J hH hJ hz⟩

end LearningDynamics312

#print axioms LearningDynamics312.mixed_label_law
namespace LearningDynamics312
open Real

lemma Batch.core_score_bound {C} (b : Batch C) (hc : 1 < C) :
    max b.meanEntropy b.uncertainty ≤ b.disagreement + b.uncertainty := by
  apply max_le
  · by_cases hn : b.active.Nonempty
    · have hlog : 0 < log (C : ℝ) := log_pos (by exact_mod_cast hc)
      have hw : b.w ≤ 1 := by
        unfold Batch.w
        apply inv_le_one_of_one_le₀
        exact_mod_cast hn.card_pos
      have hc' : (2 : ℕ) ≤ C := hc
      have hhead (i : ℕ) :
          raw (b.head i).prob / log (C : ℝ) ≤ (b.head i).native := by
        unfold Head.native
        have hden : log (max 2 (b.head i).labels.card : ℕ) ≤ log (C : ℝ) := by
          apply log_le_log (by
            exact_mod_cast (lt_of_lt_of_le (by decide : 0 < 2) (le_max_left 2 _)))
          exact_mod_cast max_le hc' (by simpa using Finset.card_le_univ (b.head i).labels)
        exact div_le_div_of_nonneg_left (raw_nonneg (b.head i).toPrediction) (denom (b.head i)) hden
      have hs : (∑ i ∈ b.active, b.w * raw (b.head i).prob) / log (C : ℝ) ≤
          ∑ i ∈ b.active, (b.head i).native := by
        rw [Finset.sum_div]
        apply Finset.sum_le_sum
        intro i _
        rw [mul_div_assoc]
        exact (mul_le_of_le_one_left (div_nonneg (raw_nonneg (b.head i).toPrediction) hlog.le) hw).trans
          (hhead i)
      have hj : 0 ≤ (raw b.mean - ∑ i ∈ b.active, b.w * raw (b.head i).prob) / log (C : ℝ) :=
        div_nonneg (b.js_raw_nonneg hn) hlog.le
      have hh : 0 ≤ ∑ i ∈ b.active, (b.head i).native :=
        Finset.sum_nonneg fun i _ => (b.head i).native_nonneg
      rw [Batch.meanEntropy, Batch.disagreement, Batch.uncertainty,
        if_pos hn, if_pos hn, if_pos hn, ← ENNReal.ofReal_add hj hh]
      apply ENNReal.ofReal_le_ofReal
      rw [sub_div]
      linarith
    · simp [Batch.meanEntropy, Batch.disagreement, Batch.uncertainty, hn]
  · exact le_add_self

/-- Theorem 3.14, first estimate, with the paper's exact score and threshold. -/
theorem core_first_bound {X : Type*} [MeasurableSpace X] (μ : Measure X)
    {C : ℕ} (hc : 1 < C) (U : X → Batch C) {p : ℝ≥0∞} (hp : p ≠ 0) (hpt : p ≠ ⊤)
    (hM : AEMeasurable (fun x => (U x).meanEntropy) μ)
    (hH : AEMeasurable (fun x => (U x).uncertainty) μ)
    (hJ : AEMeasurable (fun x => (U x).disagreement) μ) :
    μ {x | p ≤ max (U x).meanEntropy (U x).uncertainty} ≤
      ((∫⁻ x, (U x).disagreement ∂μ) + (∫⁻ x, (U x).uncertainty ∂μ)) / p := by
  apply (meas_ge_le_lintegral_div (hM.max hH) hp hpt).trans
  apply ENNReal.div_le_div_right
  rw [← lintegral_add_left' hJ]
  exact lintegral_mono fun x => (U x).core_score_bound hc

/-- Theorem 3.14, a uniform loss cutoff and the resulting expansion in measure.
The cutoff here is a continuity cutoff, not the paper's explicit envelope inverse. -/
theorem core_loss_bound {X : Type*} [MeasurableSpace X] (μ : Measure X)
    {C K : ℕ} (hc : 1 < C) {p : ℝ} (hp : 0 < p) :
    ∃ δ : ℝ, δ > 0 ∧ δ ≤ 1 ∧ ∀ (truth : X → Fin C) (U : X → Batch C),
      (∀ x, (U x).active.card ≤ K) →
      AEMeasurable (fun x => (U x).totalLoss (truth x)) μ →
      μ {x | ENNReal.ofReal p ≤ max (U x).meanEntropy (U x).uncertainty} ≤
        (∫⁻ x, (U x).totalLoss (truth x) ∂μ) / ENNReal.ofReal δ := by
  obtain ⟨δ,hδ,hδ1,hsmall⟩ := jointly_small C K hc (half_pos hp)
  refine ⟨δ,hδ,hδ1,fun truth U hK hm => ?_⟩
  apply le_trans _ (meas_ge_le_lintegral_div hm (ENNReal.ofReal_pos.mpr hδ).ne' ENNReal.ofReal_ne_top)
  apply measure_mono
  intro x hx
  change ENNReal.ofReal δ ≤ (U x).totalLoss (truth x)
  apply le_of_not_gt
  intro hl
  have hh := hsmall (U x) (truth x) (hK x) hl
  have hlt : ENNReal.ofReal (p / 2) < ENNReal.ofReal p :=
    (ENNReal.ofReal_lt_ofReal_iff hp).2 (half_lt_self hp)
  exact not_lt_of_ge (show ENNReal.ofReal p ≤ _ from hx) ((max_le hh.2.2 hh.1).trans_lt hlt)

end LearningDynamics312

#print axioms LearningDynamics312.core_first_bound
#print axioms LearningDynamics312.core_loss_bound

namespace LearningDynamics312
open Real

/-- Nonnegative cross-entropy, with 0·log 0 = 0, and +∞ for positive mass at a zero. -/
noncomputable def extendedCross {C : ℕ} (z y : Fin C → ℝ) : ℝ≥0∞ :=
  ∑ a, if z a = 0 then 0 else if y a = 0 then ⊤ else
    ENNReal.ofReal (-z a * log (y a) / log (C : ℝ))

/-- The finite expression from Definition 3.2; the two collections are independent. -/
noncomputable def cross {C : ℕ} (z y : Fin C → ℝ) : ℝ :=
  (∑ a, -z a * log (y a)) / log (C : ℝ)

noncomputable def rjs {C : ℕ} (Y Z : Batch C) : ℝ :=
  (∑ j ∈ Y.active, ∑ k ∈ Z.active, Y.w * Z.w * cross (Z.head k).prob (Y.head j).prob) -
    cross Z.mean Y.mean

/-- In the extended case, make the undefined ∞−∞ boundary explicit. -/
noncomputable def rjsExtended {C : ℕ} (Y Z : Batch C) : Option ℝ≥0∞ :=
  let avg := (∑ j ∈ Y.active, ∑ k ∈ Z.active,
    ENNReal.ofReal (Y.w * Z.w) * extendedCross (Z.head k).prob (Y.head j).prob)
  let ref := extendedCross Z.mean Y.mean
  if avg = ⊤ ∧ ref = ⊤ then none else some (avg - ref)

lemma cross_expansion {C : ℕ} (Y Z : Batch C) :
    (∑ j ∈ Y.active, ∑ k ∈ Z.active, Y.w * Z.w * cross (Z.head k).prob (Y.head j).prob) =
      (∑ a, Z.mean a * (∑ j ∈ Y.active, Y.w * -log ((Y.head j).prob a))) / log (C : ℝ) := by
  unfold cross
  simp_rw [← mul_div_assoc, ← Finset.sum_div, Finset.mul_sum]
  congr 1
  calc
    (∑ j ∈ Y.active, ∑ k ∈ Z.active, ∑ a,
        Y.w * Z.w * (-(Z.head k).prob a * log ((Y.head j).prob a))) =
      ∑ a, ∑ j ∈ Y.active, ∑ k ∈ Z.active,
        (Z.w * (Z.head k).prob a) * (Y.w * -log ((Y.head j).prob a)) := by
        have swap (j : ℕ) :
            (∑ k ∈ Z.active, ∑ a, Y.w * Z.w * (-(Z.head k).prob a * log ((Y.head j).prob a))) =
              ∑ a, ∑ k ∈ Z.active,
                (Z.w * (Z.head k).prob a) * (Y.w * -log ((Y.head j).prob a)) := by
          rw [Finset.sum_comm]
          apply Finset.sum_congr rfl
          intro a _
          apply Finset.sum_congr rfl
          intro k _
          ring
        simp_rw [swap]
        exact Finset.sum_comm
    _ = _ := by
      apply Finset.sum_congr rfl
      intro a _
      simp only [← Finset.sum_mul, ← Finset.mul_sum, Batch.mean]

/-- Nonnegativity of the relative JS gap with finite cross-entropies on the reference support. -/
theorem rjs_nonneg {C : ℕ} (hc : 1 < C) (Y Z : Batch C) (hY : Y.active.Nonempty)
    (hfin : ∀ a : Fin C, 0 < Z.mean a → ∀ j ∈ Y.active, 0 < (Y.head j).prob a) :
    0 ≤ rjs Y Z := by
  unfold rjs
  rw [cross_expansion]
  apply sub_nonneg.mpr
  unfold cross
  apply div_le_div_of_nonneg_right _ (log_nonneg (by exact_mod_cast hc.le))
  apply Finset.sum_le_sum
  intro a _
  by_cases hz : Z.mean a = 0
  · simp [hz]
  · have hz' : 0 ≤ Z.mean a :=
      Finset.sum_nonneg fun k _ => mul_nonneg Z.w_nonneg ((Z.head k).nonneg a)
    have hj := strictConcaveOn_log_Ioi.concaveOn.le_map_sum (t := Y.active)
      (w := fun _ => Y.w) (p := fun j => (Y.head j).prob a)
      (fun _ _ => Y.w_nonneg) (Y.sum_w hY)
      (fun j h => hfin a (lt_of_le_of_ne hz' (Ne.symm hz)) j h)
    have hh : -log (Y.mean a) ≤ ∑ j ∈ Y.active, Y.w * -log ((Y.head j).prob a) := by
      simp only [smul_eq_mul, ← Batch.mean.eq_1] at hj
      simp only [mul_neg, Finset.sum_neg_distrib]
      exact neg_le_neg hj
    simpa only [neg_mul, mul_neg] using mul_le_mul_of_nonneg_left hh hz'

end LearningDynamics312

#print axioms LearningDynamics312.rjs_nonneg

namespace LearningDynamics312
open Real Asymptotics

noncomputable def qTerm (t s : ℝ) : ℝ := 1 - t ^ (-min s 1)

noncomputable def omega (t s : ℝ) : ℝ :=
  (negMulLog (qTerm t s) + negMulLog (1 - qTerm t s) +
    qTerm t s * log (t - 1)) / log t

private lemma term_le_one_sub {q : ℝ} (hq : 0 < q) : negMulLog q ≤ 1 - q := by
  have h' := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (inv_pos.mpr hq)) hq.le
  rw [log_inv, mul_sub, mul_inv_cancel₀ hq.ne', mul_one] at h'
  unfold negMulLog
  nlinarith

/-- Proposition 2.7: the sharp leading expansion as the loss goes to zero from above. -/
theorem omega_small_loss {t : ℝ} (ht : 2 ≤ t) :
    (fun s => omega t s - s * log (1 / s)) =O[𝓝[>] (0 : ℝ)] (fun s => s) := by
  let a := log t
  have ha : 0 < a := log_pos (by linarith)
  have ht0 : 0 < t := by linarith
  let B := |log (a/2)| + |log a|
  have hB : 0 ≤ B := add_nonneg (abs_nonneg _) (abs_nonneg _)
  refine Asymptotics.isBigO_iff.mpr ⟨(a^2 + a * B + a + a * |log (t-1)|) / a, ?_⟩
  have hd : 0 < min (1 : ℝ) (1/a) := lt_min zero_lt_one (div_pos zero_lt_one ha)
  have hup : ∀ᶠ s : ℝ in 𝓝[>] (0 : ℝ), s < min 1 (1/a) :=
    nhdsWithin_le_nhds (Iio_mem_nhds hd)
  have hlo : ∀ᶠ s : ℝ in 𝓝[>] (0 : ℝ), 0 < s := self_mem_nhdsWithin
  filter_upwards [hup, hlo] with s hs hs0
  have hs1 : s ≤ 1 := hs.le.trans (min_le_left _ _)
  have has : a * s ≤ 1 := by
    have hh := (le_div_iff₀ ha).mp (hs.le.trans (min_le_right _ _))
    simpa [mul_comm] using hh
  let w := a * s
  have hw : 0 < w := mul_pos ha hs0
  have hw1 : w ≤ 1 := has
  let q := qTerm t s
  have hq_def : q = 1 - exp (-w) := by
    unfold q qTerm w a
    rw [min_eq_left hs1, rpow_def_of_pos ht0, mul_neg]
  have hq_low : w/(1+w) ≤ q := by
    have he : 1+w ≤ exp w := by simpa [add_comm] using add_one_le_exp w
    have hi := (inv_le_inv₀ (exp_pos w) (show 0 < 1+w by positivity)).2 he
    rw [hq_def, exp_neg]
    have hfrac : w / (1 + w) = 1 - (1 + w)⁻¹ := by field_simp; ring
    rw [hfrac]
    linarith
  have hq_high : q ≤ w := by
    rw [hq_def]
    linarith [add_one_le_exp (-w)]
  have hq0 : 0 < q := (div_pos hw (by positivity)).trans_le hq_low
  have hq1 : q < 1 := by rw [hq_def]; linarith [exp_pos (-w)]
  have herr : |q - w| ≤ w^2 := by
    rw [abs_of_nonpos (sub_nonpos.mpr hq_high)]
    have hfrac : w * w - (w - w / (1+w)) ≥ 0 := by
      have h : w - w / (1+w) = w^2/(1+w) := by field_simp; ring
      rw [h]
      have hle : w^2 / (1+w) ≤ w^2 / 1 :=
        div_le_div_of_nonneg_left (sq_nonneg w) zero_lt_one (by linarith)
      nlinarith
    linarith
  have hhalf : w/2 ≤ q := (div_le_div_of_nonneg_left hw.le (by positivity) (by linarith)).trans hq_low
  have hqa : a/2 ≤ q/s := by
    apply (le_div_iff₀ hs0).2
    dsimp [w] at hhalf
    nlinarith only [hhalf]
  have hqb : q/s ≤ a := (div_le_iff₀ hs0).2 hq_high
  have habs : |log (q/s)| ≤ B := by
    have hl := log_le_log (half_pos ha) hqa
    have hr := log_le_log (div_pos hq0 hs0) hqb
    apply abs_le.mpr
    constructor
    · linarith [neg_abs_le (log (a/2)), abs_nonneg (log a)]
    · linarith [le_abs_self (log a), abs_nonneg (log (a/2))]
  have hdlog : log q = log s + log (q/s) := by
    rw [log_div hq0.ne' hs0.ne']
    ring
  have h1 : |(q - w) * log s| ≤ a^2 * s := by
    rw [abs_mul]
    calc
      |q - w| * |log s| ≤ w^2 * |log s| :=
        mul_le_mul_of_nonneg_right herr (abs_nonneg _)
      _ = a^2 * s * (s * |log s|) := by unfold w; ring
      _ ≤ a^2 * s * 1 := by
        apply mul_le_mul_of_nonneg_left _ (mul_nonneg (sq_nonneg _) hs0.le)
        have hlog := log_nonpos hs0.le hs1
        rw [abs_of_nonpos hlog]
        have hh := term_le_one_sub hs0
        unfold negMulLog at hh
        nlinarith
      _ = _ := mul_one _
  have h2 : |q * log (q/s)| ≤ a * B * s := by
    rw [abs_mul, abs_of_pos hq0]
    calc
      q * |log (q/s)| ≤ w * B := mul_le_mul hq_high habs (abs_nonneg _) hw.le
      _ = _ := by unfold w; ring
  have h3 : |negMulLog (1-q)| ≤ a*s := by
    rw [abs_of_nonneg (negMulLog_nonneg (sub_nonneg.mpr hq1.le) (by linarith))]
    have hl := term_le_one_sub (sub_pos.mpr hq1)
    linarith
  have h4 : |q * log (t-1)| ≤ a * |log (t-1)| * s := by
    rw [abs_mul, abs_of_pos hq0]
    calc
      q * |log (t-1)| ≤ w * |log (t-1)| := mul_le_mul_of_nonneg_right hq_high (abs_nonneg _)
      _ = _ := by unfold w; ring
  have heq : (omega t s - s * log (1 / s)) * a =
      -((q - w) * log s) - q * log (q/s) + negMulLog (1-q) + q * log (t-1) := by
    unfold omega
    change ((negMulLog q + negMulLog (1-q) + q*log (t-1))/a - s*log (1/s)) * a = _
    rw [one_div, log_inv, sub_mul, div_mul_cancel₀ _ ha.ne', negMulLog, hdlog]
    unfold w
    ring
  simp only [Real.norm_eq_abs, abs_of_pos hs0]
  rw [div_mul_eq_mul_div]
  rw [show |omega t s - s * log (1/s)| = |(omega t s - s * log (1/s))*a| / a by
    rw [abs_mul, abs_of_pos ha, mul_div_cancel_right₀ _ ha.ne']]
  apply div_le_div_of_nonneg_right _ ha.le
  rw [heq]
  calc
    |-((q - w) * log s) - q * log (q/s) + negMulLog (1-q) + q * log (t-1)| ≤
        |(q - w) * log s| + |q * log (q/s)| + |negMulLog (1-q)| + |q * log (t-1)| := by
      have ha1 := abs_add_le (-((q-w)*log s) - q*log (q/s) + negMulLog (1-q)) (q*log (t-1))
      have ha2 := abs_add_le (-((q-w)*log s) - q*log (q/s)) (negMulLog (1-q))
      have ha3 := abs_sub (-((q-w)*log s)) (q*log (q/s))
      rw [abs_neg] at ha3
      exact ha1.trans (add_le_add_right (ha2.trans (add_le_add_right ha3 _)) _)
    _ ≤ (a^2 + a * B + a + a * |log (t-1)|) * s := by linarith

end LearningDynamics312

#print axioms LearningDynamics312.omega_small_loss

namespace LearningDynamics312
open Asymptotics

/-- Equation (10): the deterministic ratio step, uniform as soon as empirical coverage is bounded below. -/
theorem conditional_ratio_error {a ah c ch ε κ : ℝ}
    (hc : 0 < c) (ha : 0 ≤ a) (hac : a ≤ c)
    (hκ : 0 < κ) (hcov : κ ≤ ch)
    (hA : |ah - a| ≤ ε) (hC : |ch - c| ≤ ε) :
    |a / c - ah / ch| ≤ 2 * ε / κ := by
  have hch : 0 < ch := hκ.trans_le hcov
  have he : 0 ≤ ε := (abs_nonneg _).trans hA
  have hin : 0 ≤ a/c := div_nonneg ha hc.le
  have hil : a/c ≤ 1 := (div_le_one hc).2 hac
  have hid : a/c - ah/ch = ((a/c) * (ch-c) + (a-ah))/ch := by
    field_simp
    ring
  rw [hid, abs_div, abs_of_pos hch]
  have hca := mul_le_mul hil hC (abs_nonneg _) zero_le_one
  have hha : |a - ah| ≤ ε := by rwa [abs_sub_comm]
  have hnum := abs_add_le (a/c * (ch-c)) (a-ah)
  rw [abs_mul, abs_of_nonneg hin] at hnum
  have hf : |a/c * (ch-c) + (a-ah)| ≤ 2*ε := by linarith
  exact (div_le_div_of_nonneg_right hf hch.le).trans
    (div_le_div_of_nonneg_left (by positivity) hκ hcov)

/-- The almost-sure rate reduction in Proposition 3.19. Concentration enters only
via summability of the failure events; this is not a proof of the DKW premise. -/
theorem conditional_almost_sure_rate {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) (bad : ℕ → Set Ω) (err : Ω → ℕ → ℝ) (r : ℕ → ℝ)
    {constant : ℝ} (hr : ∀ n, 0 ≤ r n)
    (hbad : (∑' n, μ (bad n)) ≠ ⊤)
    (hbound : ∀ n ω, ω ∉ bad n → |err ω n| ≤ constant * r n) :
    ∀ᵐ ω ∂μ, (err ω) =O[atTop] r := by
  filter_upwards [MeasureTheory.ae_eventually_notMem hbad] with ω hw
  refine Asymptotics.isBigO_iff.mpr ⟨constant, ?_⟩
  filter_upwards [hw] with n hn
  simpa [Real.norm_eq_abs, abs_of_nonneg (hr n)] using hbound n ω hn

end LearningDynamics312

#print axioms LearningDynamics312.conditional_ratio_error
#print axioms LearningDynamics312.conditional_almost_sure_rate

namespace LearningDynamics312

/-- Theorem 3.12 as a learning subprocess: a strictly decreasing training loss
and expanding covered domain are preserved by the common subsequence. -/
theorem learning_subprocess {X : Type*} [MeasurableSpace X]
    (μ : Measure X) [IsFiniteMeasure μ] {C K : ℕ} (hc : 1 < C)
    (truth : X → Fin C) (U : ℕ → X → Batch C)
    (hK : ∀ n x, (U n x).active.card ≤ K)
    (hmL : ∀ n, AEMeasurable (fun x => (U n x).totalLoss (truth x)) μ)
    (hmH : ∀ n, AEMeasurable (fun x => (U n x).uncertainty) μ)
    (hmJ : ∀ n, AEMeasurable (fun x => (U n x).disagreement) μ)
    (hsuccess : Tendsto (fun n => ∫⁻ x, (U n x).totalLoss (truth x) ∂μ) atTop (𝓝 0))
    (hdecr : StrictAnti (fun n => ∫⁻ x, (U n x).totalLoss (truth x) ∂μ))
    (hgrow : Monotone (fun n => {x | (U n x).active.Nonempty})) :
    let H := fun n => ∫⁻ x, (U n x).uncertainty ∂μ
    let J := fun n => ∫⁻ x, (U n x).disagreement ∂μ
    ∃ σ : ℕ → ℕ, StrictMono σ ∧ Antitone (H ∘ σ) ∧ Antitone (J ∘ σ) ∧
      Tendsto (H ∘ σ) atTop (𝓝 0) ∧ Tendsto (J ∘ σ) atTop (𝓝 0) ∧
      StrictAnti (fun n => ∫⁻ x, (U (σ n) x).totalLoss (truth x) ∂μ) ∧
      Monotone (fun n => {x | (U (σ n) x).active.Nonempty}) := by
  intro H J
  obtain ⟨_, _, σ, hs, ha, hj, ht, ht'⟩ :=
    mixed_label_law μ hc truth U hK hmL hmH hmJ hsuccess
  exact ⟨σ, hs, ha, hj, ht, ht', hdecr.comp_strictMono hs, hgrow.comp hs.monotone⟩

/-- Theorem 3.14: the mass outside any fixed positive-threshold core tends to zero. -/
theorem core_expansion {X : Type*} [MeasurableSpace X]
    (μ : Measure X) {C K : ℕ} (hc : 1 < C) {p : ℝ} (hp : 0 < p)
    (truth : X → Fin C) (U : ℕ → X → Batch C) (hK : ∀ n x, (U n x).active.card ≤ K)
    (hmL : ∀ n, AEMeasurable (fun x => (U n x).totalLoss (truth x)) μ)
    (hsuccess : Tendsto (fun n => ∫⁻ x, (U n x).totalLoss (truth x) ∂μ) atTop (𝓝 0)) :
    Tendsto (fun n => μ {x | ENNReal.ofReal p ≤ max (U n x).meanEntropy (U n x).uncertainty})
      atTop (𝓝 0) := by
  obtain ⟨δ,hδ,_,hb⟩ := core_loss_bound (K := K) μ hc hp
  have ht : Tendsto (fun n => (∫⁻ x, (U n x).totalLoss (truth x) ∂μ) / ENNReal.ofReal δ)
      atTop (𝓝 0) := by
    have h := (ENNReal.continuous_div_const (ENNReal.ofReal δ) (ENNReal.ofReal_pos.mpr hδ).ne').continuousAt
      (x := (0 : ℝ≥0∞))
    simpa using h.tendsto.comp hsuccess
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds ht
    (fun n => zero_le _) (fun n => hb truth (U n) (hK n) (hmL n))

end LearningDynamics312

#print axioms LearningDynamics312.learning_subprocess
#print axioms LearningDynamics312.core_expansion
