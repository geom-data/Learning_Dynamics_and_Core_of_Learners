import Mathlib.Probability.CDF
import Mathlib.Probability.Independence.Basic
import Mathlib.MeasureTheory.OuterMeasure.BorelCantelli
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics

open scoped ENNReal BigOperators
open Set MeasureTheory Filter

namespace LearningDynamicsDKW

noncomputable section

open Classical

/-- Number of observations strictly below the cut. -/
def countLT {n : ℕ} (u : Fin n → ℝ) (t : ℝ) : ℕ :=
  (Finset.univ.filter fun i => u i < t).card

/-- Number of observations at or below the cut, used for the right-continuous ECDF. -/
def countLE {n : ℕ} (u : Fin n → ℝ) (t : ℝ) : ℕ :=
  (Finset.univ.filter fun i => u i ≤ t).card

def empiricalCDF {n : ℕ} (u : Fin n → ℝ) (t : ℝ) : ℝ :=
  (countLE u t : ℝ) / n

theorem empiricalCDF_unit_interval {n : ℕ} (u : Fin n → ℝ) (t : ℝ) :
    empiricalCDF u t ∈ Icc (0 : ℝ) 1 := by
  refine ⟨div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _), ?_⟩
  by_cases hn : n = 0
  · simp [empiricalCDF, hn]
  have hcard : countLE u t ≤ n := by
    simpa [countLE] using Finset.card_filter_le (s := (Finset.univ : Finset (Fin n)))
      (p := fun i => u i ≤ t)
  exact (div_le_one (by exact_mod_cast Nat.pos_of_ne_zero hn)).2 (by exact_mod_cast hcard)

theorem strictCount_at_crossing_iff {n : ℕ} {u : Fin n → ℝ}
    (hu : ∀ i, u i ∈ Icc (0 : ℝ) 1) {ε : ℝ} (hε : 0 ≤ ε) :
    (∃ t ∈ Icc (0 : ℝ) 1, ε < empiricalCDF u t - t) ↔
      ∃ k ∈ Finset.Icc 1 n, k ≤ countLT u ((k : ℝ) / n - ε) := by
  constructor
  · rintro ⟨t, ht, ht'⟩
    let k : ℕ := countLE u t
    have hk : k ≤ n := by
      simpa [k, countLE] using Finset.card_filter_le (s := (Finset.univ : Finset (Fin n)))
        (p := fun i => u i ≤ t)
    have hkpos : 0 < k := by
      by_contra! h
      have h0 : k = 0 := le_antisymm h (Nat.zero_le _)
      have hf : empiricalCDF u t = 0 := by change (k : ℝ) / n = 0; rw [h0]; simp
      rw [hf] at ht'
      linarith [ht.1]
    refine ⟨k, Finset.mem_Icc.mpr ⟨hkpos, hk⟩, ?_⟩
    apply Finset.card_le_card
    intro i hi
    rw [Finset.mem_filter] at hi ⊢
    have hcut : t < (k : ℝ) / n - ε := by
      change ε < (k : ℝ) / n - t at ht'
      linarith
    exact ⟨hi.1, hi.2.trans_lt hcut⟩
  · rintro ⟨k, hk, hk'⟩
    let s := (Finset.univ : Finset (Fin n)).filter
      fun i => u i < (k : ℝ) / n - ε
    have hs : s.Nonempty := Finset.card_pos.mp ((Finset.mem_Icc.mp hk).1.trans hk')
    have hi : (s.image u).Nonempty := hs.image u
    let t := (s.image u).max' hi
    have ht : t ∈ s.image u := Finset.max'_mem _ _
    obtain ⟨i, hsi, hei⟩ := Finset.mem_image.mp ht
    have htcut : t < (k : ℝ) / n - ε := by
      rw [← hei]
      exact (Finset.mem_filter.mp hsi).2
    have hcard : k ≤ countLE u t := hk'.trans (Finset.card_le_card (t := Finset.univ.filter
      fun i => u i ≤ t) (by
        intro j hj
        exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, Finset.le_max' _ _
          (Finset.mem_image_of_mem u hj)⟩))
    have htCDF : (k : ℝ) / n ≤ empiricalCDF u t :=
      div_le_div_of_nonneg_right (by exact_mod_cast hcard) (Nat.cast_nonneg _)
    exact ⟨t, by rw [← hei]; exact hu i, by linarith⟩

/-- A lower crossing of U is an upper crossing of 1−U; ties are allowed. -/
theorem reflected_crossing {n : ℕ} (hn : 0 < n) (u : Fin n → ℝ) {ε : ℝ}
    (h : ∃ t ∈ Icc (0 : ℝ) 1, ε < t - empiricalCDF u t) :
    ∃ s ∈ Icc (0 : ℝ) 1, ε < empiricalCDF (fun i => 1 - u i) s - s := by
  obtain ⟨t, ht, he⟩ := h
  refine ⟨1-t, ⟨by linarith [ht.2], by linarith [ht.1]⟩, ?_⟩
  have hcard : n ≤ countLE u t + countLE (fun i => 1 - u i) (1-t) := by
    have hUnion : ((Finset.univ : Finset (Fin n)).filter (fun i => u i ≤ t)) ∪
        ((Finset.univ : Finset (Fin n)).filter (fun i => 1-u i ≤ 1-t)) = Finset.univ := by
      ext i
      simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
      exact (le_total (u i) t).imp id (fun h => by linarith)
    have hcu := Finset.card_union_le (s := (Finset.univ : Finset (Fin n)).filter
      (fun i => u i ≤ t)) (t := (Finset.univ : Finset (Fin n)).filter (fun i => 1-u i ≤ 1-t))
    simpa only [hUnion, Finset.card_univ, Fintype.card_fin, countLE] using hcu
  have hd : (1 : ℝ) ≤ empiricalCDF u t + empiricalCDF (fun i => 1 - u i) (1-t) := by
    simp only [empiricalCDF, ← add_div]
    exact (le_div_iff₀ (by exact_mod_cast hn)).mpr (by
      rw [one_mul]
      exact_mod_cast hcard)
  linarith

/-- A certificate of the deterministic half of the Le Boudec counting reduction. -/
theorem absolute_crossing_iff_upper_or_lower {n : ℕ} (u : Fin n → ℝ) (ε : ℝ) :
    (∃ t ∈ Icc (0 : ℝ) 1, ε < |empiricalCDF u t - t|) ↔
       (∃ t ∈ Icc (0 : ℝ) 1, ε < empiricalCDF u t - t) ∨
       (∃ t ∈ Icc (0 : ℝ) 1, ε < t - empiricalCDF u t) := by
  simp only [abs_eq_max_neg, lt_max_iff, neg_sub]
  aesop

end

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.strictCount_at_crossing_iff
#print axioms LearningDynamicsDKW.reflected_crossing

namespace LearningDynamicsDKW

open Classical

/-- The cut-preserving identity furnished by a generalized-inverse coupling.
This implication allows atoms in the target law; no continuous-CDF assumption is made. -/
theorem empiricalCDF_eq_at_coupled_cut {n : ℕ} {x u : Fin n → ℝ} {F : ℝ → ℝ}
    (hc : ∀ i t, x i ≤ t ↔ u i ≤ F t) (t : ℝ) :
    empiricalCDF x t = empiricalCDF u (F t) := by
  have he : (Finset.univ.filter (fun i => x i ≤ t)) =
      (Finset.univ.filter (fun i => u i ≤ F t)) := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact hc i t
  unfold empiricalCDF countLE
  rw [he]

theorem coupled_absolute_crossing_subset {Ω : Type*} {n : ℕ}
    (X U : Ω → Fin n → ℝ) (F : ℝ → ℝ) (hF : ∀ t, F t ∈ Icc (0 : ℝ) 1)
    (hCouple : ∀ ω i t, X ω i ≤ t ↔ U ω i ≤ F t) (ε : ℝ) :
    {ω | ∃ t, ε < |empiricalCDF (X ω) t - F t|} ⊆
      {ω | ∃ t ∈ Icc (0 : ℝ) 1, ε < |empiricalCDF (U ω) t - t|} := by
  intro ω hω
  obtain ⟨t, ht⟩ := hω
  exact ⟨F t, hF t, by simpa only [empiricalCDF_eq_at_coupled_cut (hCouple ω) t] using ht⟩

/-- The simultaneous two-sided uniform inequality follows from one-sided
bounds for the sample and its reflection, even in the presence of tied values. -/
theorem two_sided_uniform_of_one_sided {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}
    (hn : 0 < n) (P : Measure Ω) (U : Ω → Fin n → ℝ) (ε : ℝ)
    (hU : P {ω | ∃ t ∈ Icc (0 : ℝ) 1, ε < empiricalCDF (U ω) t - t} ≤
      ENNReal.ofReal (Real.exp (-2 * n * ε^2)))
    (hR : P {ω | ∃ t ∈ Icc (0 : ℝ) 1, ε < empiricalCDF (fun i => 1 - U ω i) t - t} ≤
      ENNReal.ofReal (Real.exp (-2 * n * ε^2))) :
    P {ω | ∃ t ∈ Icc (0 : ℝ) 1, ε < |empiricalCDF (U ω) t - t|} ≤
      ENNReal.ofReal (2 * Real.exp (-2 * n * ε^2)) := by
  let A : Set Ω := {ω | ∃ t ∈ Icc (0 : ℝ) 1, ε < empiricalCDF (U ω) t - t}
  let B : Set Ω := {ω | ∃ t ∈ Icc (0 : ℝ) 1, ε < empiricalCDF (fun i => 1 - U ω i) t - t}
  have hAB : {ω | ∃ t ∈ Icc (0 : ℝ) 1, ε < |empiricalCDF (U ω) t - t|} ⊆ A ∪ B := by
    intro ω hω
    rcases (absolute_crossing_iff_upper_or_lower (U ω) ε).1 hω with h | h
    · exact Or.inl h
    · exact Or.inr (reflected_crossing hn (U ω) h)
  calc
    _ ≤ P (A ∪ B) := measure_mono hAB
    _ ≤ P A + P B := measure_union_le A B
    _ ≤ ENNReal.ofReal (Real.exp (-2 * n * ε^2)) +
        ENNReal.ofReal (Real.exp (-2 * n * ε^2)) := add_le_add hU hR
    _ = _ := by rw [← ENNReal.ofReal_add (Real.exp_nonneg _) (Real.exp_nonneg _), ← two_mul]

/-- Mask correct predictions with the number 2, which is outside the JS score range. -/
noncomputable def maskedScore {X : Type*} (score : X → ℝ) (wrong : Set X) (x : X) : ℝ :=
  if x ∈ wrong then score x else 2

theorem maskedScore_sublevel {X : Type*} (score : X → ℝ) (wrong : Set X) {t : ℝ}
    (ht : t ≤ 1) :
    {x | maskedScore score wrong x ≤ t} = {x | score x ≤ t} ∩ wrong := by
  ext x
  by_cases hx : x ∈ wrong
  · simp [maskedScore, hx]
  · have h : ¬ (2 : ℝ) ≤ t := by linarith
    simp [maskedScore, hx, h]

theorem maskedScore_measurable {X : Type*} [MeasurableSpace X]
    {score : X → ℝ} {wrong : Set X} (hscore : Measurable score) (hw : MeasurableSet wrong) :
    Measurable (maskedScore score wrong) :=
  hscore.piecewise hw measurable_const

/-- At the manuscript's radius the union of the two DKW errors is at most δ. -/
theorem two_dkw_radii {n : ℕ} (hn : 0 < n) {δ : ℝ} (hd0 : 0 < δ) (hd1 : δ < 1) :
    2 * Real.exp (-2 * n * (Real.sqrt (Real.log (4 / δ) / (2 * n)))^2) +
    2 * Real.exp (-2 * n * (Real.sqrt (Real.log (4 / δ) / (2 * n)))^2) = δ := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hlog : 0 ≤ Real.log (4 / δ) :=
    Real.log_nonneg ((le_div_iff₀ hd0).2 (by linarith))
  rw [Real.sq_sqrt (div_nonneg hlog (by positivity))]
  have he : -2 * (n : ℝ) * (Real.log (4 / δ) / (2 * n)) = -Real.log (4 / δ) := by
    field_simp
  rw [he, Real.exp_neg, Real.exp_log (by positivity)]
  field_simp
  ring

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.coupled_absolute_crossing_subset
#print axioms LearningDynamicsDKW.two_sided_uniform_of_one_sided
#print axioms LearningDynamicsDKW.maskedScore_measurable
#print axioms LearningDynamicsDKW.two_dkw_radii

namespace LearningDynamicsDKW

open Classical
open scoped Topology
open ProbabilityTheory

theorem indicator_eq_at_rational_approximation (r : ℝ) :
    ∃ q : ℕ → ℚ, (∀ k, r < (q k : ℝ)) ∧ Tendsto (fun k => (q k : ℝ)) atTop (𝓝 r) := by
  obtain ⟨q, _, hq, hlim⟩ := Real.exists_seq_rat_strictAnti_tendsto r
  exact ⟨q, hq, hlim⟩

theorem continuousWithinAt_indicator_cut (v t : ℝ) :
    ContinuousWithinAt (fun s : ℝ => if v ≤ s then (1 : ℝ) else 0) (Ici t) t := by
  by_cases ht : v ≤ t
  · have heq : (fun s : ℝ => (1 : ℝ)) =ᶠ[𝓝[Ici t] t]
        (fun s : ℝ => if v ≤ s then (1 : ℝ) else 0) := by
      filter_upwards [self_mem_nhdsWithin] with s hs
      simp [ht.trans (show t ≤ s from hs)]
    exact continuousWithinAt_const.congr_of_eventuallyEq heq.symm (by simp [ht])
  · have heq : (fun s : ℝ => (0 : ℝ)) =ᶠ[𝓝[Ici t] t]
        (fun s : ℝ => if v ≤ s then (1 : ℝ) else 0) := by
      filter_upwards [nhdsWithin_le_nhds (Iio_mem_nhds (lt_of_not_ge ht))] with s hs
      simp [not_le.mpr (show s < v from hs)]
    exact continuousWithinAt_const.congr_of_eventuallyEq heq.symm (by simp [ht])

theorem empiricalCDF_as_sum {n : ℕ} (u : Fin n → ℝ) (t : ℝ) :
    empiricalCDF u t = (∑ i, if u i ≤ t then (1 : ℝ) else 0) / n := by
  unfold empiricalCDF countLE
  rw [Finset.sum_boole]

theorem empiricalCDF_rightContinuous {n : ℕ} (u : Fin n → ℝ) (t : ℝ) :
    ContinuousWithinAt (empiricalCDF u) (Ici t) t := by
  rw [show empiricalCDF u = _ from funext (empiricalCDF_as_sum u)]
  have h (I : Finset (Fin n)) :
      ContinuousWithinAt (fun s : ℝ => ∑ i ∈ I, if u i ≤ s then (1 : ℝ) else 0) (Ici t) t := by
    induction I using Finset.induction_on with
    | empty => simpa only [Finset.sum_empty] using (continuousWithinAt_const (b := (0 : ℝ)))
    | @insert i I hi IH =>
      simp only [Finset.sum_insert hi]
      exact (continuousWithinAt_indicator_cut (u i) t).add IH
  exact (h Finset.univ).div_const _

/-- The all-real deviation event has a rational witness. In particular it can
be represented by a countable union, even when the true CDF has atoms. -/
theorem rational_deviation_witness {n : ℕ} (u : Fin n → ℝ) (ν : Measure ℝ) (ε : ℝ) :
    (∃ t : ℝ, ε < |empiricalCDF u t - cdf ν t|) ↔
    (∃ q : ℚ, ε < |empiricalCDF u q - cdf ν q|) := by
  constructor
  · rintro ⟨t, ht⟩
    obtain ⟨q, hq, hlim⟩ := indicator_eq_at_rational_approximation t
    have hlim' : Tendsto (fun k => (q k : ℝ)) atTop (𝓝[Ici t] t) :=
      tendsto_nhdsWithin_iff.mpr ⟨hlim, Eventually.of_forall fun k => (hq k).le⟩
    have hC := ((empiricalCDF_rightContinuous u t).sub ((cdf ν).right_continuous t)).abs
    have hh := hC.tendsto.comp hlim'
    have he : ∀ᶠ k in atTop, ε < |empiricalCDF u (q k) - cdf ν (q k)| :=
      (tendsto_order.mp hh).1 ε ht
    obtain ⟨k, hk⟩ := he.exists
    exact ⟨q k, hk⟩
  · rintro ⟨q, hq⟩
    exact ⟨q, hq⟩

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.rational_deviation_witness

namespace LearningDynamicsDKW
open scoped Topology
open ProbabilityTheory

noncomputable def cdfQuantile (ν : Measure ℝ) (u : ℝ) : ℝ :=
  sInf {t | u ≤ cdf ν t}

/-- Exact cut equivalence for the quantile of any CDF, including jumps.
Only open-unit uniforms are needed, since endpoints have zero probability. -/
theorem cdfQuantile_le_iff (ν : Measure ℝ) {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (t : ℝ) :
    cdfQuantile ν u ≤ t ↔ u ≤ cdf ν t := by
  have hnonempty : {b : ℝ | u ≤ cdf ν b}.Nonempty := by
    have he := (tendsto_order.mp (tendsto_cdf_atTop ν)).1 u hu.2
    obtain ⟨b, hb⟩ := he.exists
    exact ⟨b, hb.le⟩
  have hbounded : BddBelow {b : ℝ | u ≤ cdf ν b} := by
    have he := (tendsto_order.mp (tendsto_cdf_atBot ν)).2 u hu.1
    obtain ⟨b, hb⟩ := he.exists
    refine ⟨b, fun x hx => ?_⟩
    by_contra! h
    exact (not_le_of_gt ((monotone_cdf ν h.le).trans_lt hb)) hx
  constructor
  · intro h
    by_contra! h'
    obtain ⟨q, hq, hlim⟩ := indicator_eq_at_rational_approximation t
    have hlim' : Tendsto (fun k => (q k : ℝ)) atTop (𝓝[Ici t] t) :=
      tendsto_nhdsWithin_iff.mpr ⟨hlim, Eventually.of_forall fun k => (hq k).le⟩
    have htend := ((cdf ν).right_continuous t).tendsto.comp hlim'
    obtain ⟨k, hk⟩ := ((tendsto_order.mp htend).2 u h').exists
    have hlower : (q k : ℝ) ≤ cdfQuantile ν u := by
      apply le_csInf hnonempty
      intro w hw
      by_contra! hkw
      exact (not_le_of_gt ((monotone_cdf ν hkw.le).trans_lt hk)) hw
    exact (not_lt_of_ge (hlower.trans h)) (hq k)
  · intro h
    exact csInf_le hbounded h

theorem cdf_quantile_sample_crossing_subset {Ω : Type*} {n : ℕ}
    (ν : Measure ℝ) (U : Ω → Fin n → ℝ) (hU : ∀ ω i, U ω i ∈ Ioo (0 : ℝ) 1)
    (ε : ℝ) :
    {ω | ∃ t, ε < |empiricalCDF (fun i => cdfQuantile ν (U ω i)) t - cdf ν t|} ⊆
      {ω | ∃ t ∈ Icc (0 : ℝ) 1, ε < |empiricalCDF (U ω) t - t|} :=
  coupled_absolute_crossing_subset _ U (cdf ν)
    (fun t => ⟨cdf_nonneg ν t, cdf_le_one ν t⟩)
    (fun ω i t => cdfQuantile_le_iff ν (hU ω i) t) ε

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.cdfQuantile_le_iff
#print axioms LearningDynamicsDKW.cdf_quantile_sample_crossing_subset

namespace LearningDynamicsDKW

open Classical ProbabilityTheory

theorem empiricalCDF_measurable {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}
    {X : Ω → Fin n → ℝ} (hX : ∀ i, Measurable fun ω => X ω i) (t : ℝ) :
    Measurable fun ω => empiricalCDF (X ω) t := by
  simp_rw [empiricalCDF_as_sum]
  have h (I : Finset (Fin n)) :
      Measurable fun ω => ∑ i ∈ I, if X ω i ≤ t then (1 : ℝ) else 0 := by
    induction I using Finset.induction_on with
    | empty => simpa only [Finset.sum_empty] using (measurable_const (a := (0 : ℝ)))
    | @insert i I hi IH =>
      simp only [Finset.sum_insert hi]
      exact (measurable_const.piecewise (measurableSet_le (hX i) measurable_const)
        measurable_const).add IH
  exact (h Finset.univ).div_const _

/-- The event that the ECDF exceeds the allowed CDF error at any real cut is measurable. -/
theorem measurableSet_all_real_deviation {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}
    {X : Ω → Fin n → ℝ} (hX : ∀ i, Measurable fun ω => X ω i) (ν : Measure ℝ) (ε : ℝ) :
    MeasurableSet {ω | ∃ t : ℝ, ε < |empiricalCDF (X ω) t - cdf ν t|} := by
  have heq : {ω | ∃ t : ℝ, ε < |empiricalCDF (X ω) t - cdf ν t|} =
      ⋃ q : ℚ, {ω | ε < |empiricalCDF (X ω) q - cdf ν q|} := by
    ext ω
    simpa only [mem_setOf_eq, mem_iUnion] using rational_deviation_witness (X ω) ν ε
  rw [heq]
  exact MeasurableSet.iUnion fun q =>
    measurableSet_lt measurable_const (continuous_abs.measurable.comp ((empiricalCDF_measurable hX q).sub measurable_const))

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.measurableSet_all_real_deviation

namespace LearningDynamicsDKW

open Classical ProbabilityTheory

/-- The exact probabilistic bottleneck for the discrete-time DKWM proof:
the union of count crossings, not tail control at each cut separately. -/
def CountCrossing {Ω : Type*} {n : ℕ} (U : Ω → Fin n → ℝ) (ε : ℝ) : Set Ω :=
  {ω | ∃ k ∈ Finset.Icc 1 n, k ≤ countLT (U ω) ((k : ℝ) / n - ε)}

theorem upper_crossing_eq_count_crossing {Ω : Type*} {n : ℕ}
    (U : Ω → Fin n → ℝ) (hUnit : ∀ ω i, U ω i ∈ Icc (0 : ℝ) 1)
    {ε : ℝ} (hε : 0 ≤ ε) :
    {ω | ∃ t ∈ Icc (0 : ℝ) 1, ε < empiricalCDF (U ω) t - t} = CountCrossing U ε := by
  ext ω
  exact strictCount_at_crossing_iff (hUnit ω) hε

/-- Once the sharp concentration of the count-crossing event is proved for
uniform samples, reflection and quantile comparison give the stated sharp
two-sided constant for the sample obtained by a quantile map. -/
theorem quantile_dkw_of_sharp_count_crossing {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}
    (hn : 0 < n) (P : Measure Ω) (ν : Measure ℝ) (U : Ω → Fin n → ℝ)
    (hU : ∀ ω i, U ω i ∈ Ioo (0 : ℝ) 1) {ε : ℝ} (hε : 0 ≤ ε)
    (hCount : P (CountCrossing U ε) ≤ ENNReal.ofReal (Real.exp (-2 * n * ε^2)))
    (hReflect : P (CountCrossing (fun ω i => 1 - U ω i) ε) ≤
      ENNReal.ofReal (Real.exp (-2 * n * ε^2))) :
    P {ω | ∃ t, ε < |empiricalCDF (fun i => cdfQuantile ν (U ω i)) t - cdf ν t|} ≤
      ENNReal.ofReal (2 * Real.exp (-2 * n * ε^2)) := by
  apply (measure_mono (cdf_quantile_sample_crossing_subset ν U hU ε)).trans
  apply two_sided_uniform_of_one_sided hn P U ε
  · simpa only [upper_crossing_eq_count_crossing U (fun ω i => ⟨(hU ω i).1.le, (hU ω i).2.le⟩) hε]
      using hCount
  · have hr (ω : Ω) (i : Fin n) : 1 - U ω i ∈ Icc (0 : ℝ) 1 :=
      ⟨by linarith [(hU ω i).2], by linarith [(hU ω i).1]⟩
    simpa only [upper_crossing_eq_count_crossing (fun ω i => 1 - U ω i) hr hε] using hReflect

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.quantile_dkw_of_sharp_count_crossing

namespace LearningDynamicsDKW

open Classical ProbabilityTheory

noncomputable def totalQuantile (ν : Measure ℝ) (u : ℝ) : ℝ :=
  if u ∈ Ioo (0 : ℝ) 1 then cdfQuantile ν u else 0

theorem measurable_totalQuantile (ν : Measure ℝ) : Measurable (totalQuantile ν) := by
  apply measurable_of_Iic
  intro t
  by_cases ht : 0 ≤ t
  · have he : totalQuantile ν ⁻¹' Iic t =
        (Ioo (0 : ℝ) 1 ∩ Iic (cdf ν t)) ∪ (Ioo (0 : ℝ) 1)ᶜ := by
      ext u
      by_cases hu : u ∈ Ioo (0 : ℝ) 1
      · simp [totalQuantile, hu, cdfQuantile_le_iff ν hu t]
      · simp [totalQuantile, hu, ht]
    rw [he]
    exact (measurableSet_Ioo.inter measurableSet_Iic).union measurableSet_Ioo.compl
  · have he : totalQuantile ν ⁻¹' Iic t = Ioo (0 : ℝ) 1 ∩ Iic (cdf ν t) := by
      ext u
      by_cases hu : u ∈ Ioo (0 : ℝ) 1
      · simp [totalQuantile, hu, cdfQuantile_le_iff ν hu t]
      · simp [totalQuantile, hu, ht]
    rw [he]
    exact measurableSet_Ioo.inter measurableSet_Iic

/-- A uniform scalar's quantile image has the prescribed real law, including
discrete and mixed laws. We assume the usual uniform sublevel probabilities. -/
theorem uniform_quantile_pushforward {Ω : Type*} [MeasurableSpace Ω]
    (P : Measure Ω) [IsProbabilityMeasure P] (ν : Measure ℝ) [IsProbabilityMeasure ν]
    {U : Ω → ℝ} (hU : Measurable U) (hu : ∀ᵐ ω ∂P, U ω ∈ Ioo (0 : ℝ) 1)
    (hf : ∀ t ∈ Icc (0 : ℝ) 1, P {ω | U ω ≤ t} = ENNReal.ofReal t) :
    P.map (totalQuantile ν ∘ U) = ν := by
  have hm := (measurable_totalQuantile ν).comp hU
  letI : IsProbabilityMeasure (P.map (totalQuantile ν ∘ U)) := Measure.isProbabilityMeasure_map hm.aemeasurable
  apply Measure.ext_of_Iic
  intro t
  rw [Measure.map_apply hm measurableSet_Iic, ← ofReal_cdf ν t]
  have he : ((totalQuantile ν ∘ U) ⁻¹' Iic t) =ᵐ[P] {ω | U ω ≤ cdf ν t} := by
    filter_upwards [hu] with ω hω
    apply propext
    change totalQuantile ν (U ω) ≤ t ↔ U ω ≤ cdf ν t
    simpa [totalQuantile, hω] using cdfQuantile_le_iff ν hω t
  exact (measure_congr he).trans (hf _ ⟨cdf_nonneg ν t, cdf_le_one ν t⟩)

theorem quantile_preserves_independence {Ω ι : Type*} [MeasurableSpace Ω]
    (P : Measure Ω) (ν : Measure ℝ) (U : ι → Ω → ℝ)
    (hInd : iIndepFun U P) :
    iIndepFun (fun i => totalQuantile ν ∘ U i) P :=
  hInd.comp (fun _ => totalQuantile ν) (fun _ => measurable_totalQuantile ν)

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.uniform_quantile_pushforward
#print axioms LearningDynamicsDKW.quantile_preserves_independence

namespace LearningDynamicsDKW

open Classical ProbabilityTheory

/-- The simultaneous coverage and error-mass confidence event follows by applying
the two-sided inequality twice. The actual sharp inequalities are hypotheses. -/
theorem joint_failure_bound_of_dkw {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}
    (hn : 0 < n) (P : Measure Ω) {δ : ℝ} (hd0 : 0 < δ) (hd1 : δ < 1)
    (S T : Ω → Fin n → ℝ) (ν ξ : Measure ℝ) :
    let ε := Real.sqrt (Real.log (4 / δ) / (2 * n))
    let A : Set Ω := {ω | ∃ t : ℝ, ε < |empiricalCDF (S ω) t - cdf ν t|}
    let B : Set Ω := {ω | ∃ t : ℝ, ε < |empiricalCDF (T ω) t - cdf ξ t|}
    P A ≤ ENNReal.ofReal (2 * Real.exp (-2 * n * ε^2)) →
    P B ≤ ENNReal.ofReal (2 * Real.exp (-2 * n * ε^2)) →
    P (A ∪ B) ≤ ENNReal.ofReal δ := by
  intro ε A B hA hB
  calc
    _ ≤ P A + P B := measure_union_le A B
    _ ≤ ENNReal.ofReal (2 * Real.exp (-2 * n * ε^2)) +
        ENNReal.ofReal (2 * Real.exp (-2 * n * ε^2)) := add_le_add hA hB
    _ = _ := by
      rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
      exact congrArg ENNReal.ofReal (two_dkw_radii hn hd0 hd1)

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.joint_failure_bound_of_dkw

namespace LearningDynamicsDKW

open Classical ProbabilityTheory

/-- Transport of the concentration event between two independent samples with
the same marginals. This packages the standard product-law step. -/
theorem deviation_measure_eq_of_same_iid_law {Ω Ψ : Type*}
    [MeasurableSpace Ω] [MeasurableSpace Ψ] {n : ℕ}
    (P : Measure Ω) [IsProbabilityMeasure P] (R : Measure Ψ) [IsProbabilityMeasure R]
    (ν : Measure ℝ) (X : Fin n → Ω → ℝ) (Y : Fin n → Ψ → ℝ) (ε : ℝ)
    (hX : ∀ i, Measurable (X i)) (hY : ∀ i, Measurable (Y i))
    (hXi : iIndepFun X P) (hYi : iIndepFun Y R)
    (hXlaw : ∀ i, P.map (X i) = ν) (hYlaw : ∀ i, R.map (Y i) = ν) :
    P {ω | ∃ t : ℝ, ε < |empiricalCDF (fun i => X i ω) t - cdf ν t|} =
    R {ψ | ∃ t : ℝ, ε < |empiricalCDF (fun i => Y i ψ) t - cdf ν t|} := by
  let E : Set (Fin n → ℝ) := {u | ∃ t : ℝ, ε < |empiricalCDF u t - cdf ν t|}
  have hE : MeasurableSet E := measurableSet_all_real_deviation (fun i => measurable_pi_apply i) ν ε
  have hmapX := (iIndepFun_iff_map_fun_eq_pi_map fun i => (hX i).aemeasurable).1 hXi
  have hmapY := (iIndepFun_iff_map_fun_eq_pi_map fun i => (hY i).aemeasurable).1 hYi
  rw [show {ω | ∃ t : ℝ, ε < |empiricalCDF (fun i => X i ω) t - cdf ν t|} =
      (fun ω i => X i ω) ⁻¹' E from rfl,
    show {ψ | ∃ t : ℝ, ε < |empiricalCDF (fun i => Y i ψ) t - cdf ν t|} =
      (fun ψ i => Y i ψ) ⁻¹' E from rfl,
    ← Measure.map_apply (measurable_pi_lambda _ hX) hE,
    ← Measure.map_apply (measurable_pi_lambda _ hY) hE, hmapX, hmapY]
  simp_rw [hXlaw, hYlaw]

/-- Sharp two-sided uniform concentration suffices for any independent real
sample of the prescribed law. Uniform endpoints are excluded only almost surely. -/
theorem dkw_of_uniform_reference {Ω Ψ : Type*}
    [MeasurableSpace Ω] [MeasurableSpace Ψ] {n : ℕ}
    (P : Measure Ω) [IsProbabilityMeasure P] (R : Measure Ψ) [IsProbabilityMeasure R]
    (ν : Measure ℝ) [IsProbabilityMeasure ν]
    (X : Fin n → Ω → ℝ) (U : Fin n → Ψ → ℝ) (ε : ℝ)
    (hX : ∀ i, Measurable (X i)) (hU : ∀ i, Measurable (U i))
    (hXi : iIndepFun X P) (hUi : iIndepFun U R)
    (hXlaw : ∀ i, P.map (X i) = ν) (hUint : ∀ i, ∀ᵐ ψ ∂R, U i ψ ∈ Ioo (0 : ℝ) 1)
    (hUlaw : ∀ i t, t ∈ Icc (0 : ℝ) 1 → R {ψ | U i ψ ≤ t} = ENNReal.ofReal t)
    (hBound : R {ψ | ∃ t ∈ Icc (0 : ℝ) 1, ε < |empiricalCDF (fun i => U i ψ) t - t|} ≤
      ENNReal.ofReal (2 * Real.exp (-2 * n * ε^2))) :
    P {ω | ∃ t : ℝ, ε < |empiricalCDF (fun i => X i ω) t - cdf ν t|} ≤
      ENNReal.ofReal (2 * Real.exp (-2 * n * ε^2)) := by
  let Y : Fin n → Ψ → ℝ := fun i => totalQuantile ν ∘ U i
  have hm : ∀ i, Measurable (Y i) := fun i => (measurable_totalQuantile ν).comp (hU i)
  have hi : iIndepFun Y R := quantile_preserves_independence R ν U hUi
  have hlaw : ∀ i, R.map (Y i) = ν :=
    fun i => uniform_quantile_pushforward R ν (hU i) (hUint i) (hUlaw i)
  rw [deviation_measure_eq_of_same_iid_law P R ν X Y ε hX hm hXi hi hXlaw hlaw]
  apply le_trans _ hBound
  apply measure_mono_ae
  filter_upwards [ae_all_iff.2 hUint] with ψ hp hψ
  obtain ⟨t, ht⟩ := hψ
  refine ⟨cdf ν t, ⟨cdf_nonneg ν t, cdf_le_one ν t⟩, ?_⟩
  have hc : ∀ i v, Y i ψ ≤ v ↔ U i ψ ≤ cdf ν v := by
    intro i v
    simpa [Y, totalQuantile, hp i] using cdfQuantile_le_iff ν (hp i) v
  simpa only [empiricalCDF_eq_at_coupled_cut hc t] using ht

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.deviation_measure_eq_of_same_iid_law
#print axioms LearningDynamicsDKW.dkw_of_uniform_reference
