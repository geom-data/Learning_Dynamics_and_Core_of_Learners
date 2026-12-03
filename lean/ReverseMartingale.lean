import FiniteFibers
import UniformHandoff

open Set MeasureTheory ProbabilityTheory
open scoped ENNReal BigOperators

namespace LearningDynamicsDKW

private noncomputable def observe {Ω : Type*} {n m : ℕ} (U : Fin n → Ω → ℝ)
    (t : ℕ → ℝ) (k : ℕ) (ω : Ω) (i : Fin n) (j : Fin (m+1)) : Bool :=
  if j.val ≤ k then decide (U i ω < t j) else false

private lemma obs_measurable {Ω : Type*} [MeasurableSpace Ω] {n m : ℕ}
    (U : Fin n → Ω → ℝ) (hm : ∀ i, Measurable (U i)) (t : ℕ → ℝ) (k : ℕ) :
    Measurable (observe (m := m) U t k) := by
  classical
  apply measurable_pi_lambda _; intro i
  apply measurable_pi_lambda _; intro j
  by_cases h : j.val ≤ k
  · simp only [observe, if_pos h]
    have hset : MeasurableSet {ω | U i ω < t j} := measurableSet_lt (hm i) measurable_const
    have hh : (fun ω => decide (U i ω < t j)) =
        ({ω | U i ω < t j} : Set Ω).piecewise (fun _ => true) (fun _ => false) := by
      funext ω
      by_cases hh : U i ω < t j <;> simp [Set.piecewise,hh]
    rw [hh]
    exact Measurable.piecewise hset measurable_const measurable_const
  · simp [observe,h,measurable_const]

private noncomputable def obsFiltration {Ω : Type*} [MeasurableSpace Ω] {n m : ℕ}
    (U : Fin n → Ω → ℝ) (hm : ∀ i, Measurable (U i)) (t : ℕ → ℝ) :
    Filtration ℕ ‹MeasurableSpace Ω› where
  seq k := MeasurableSpace.comap (observe (m := m) U t k) inferInstance
  le' k := (obs_measurable (m := m) U hm t k).comap_le
  mono' := by
    intro k k' hk
    let trunc (v : Fin n → Fin (m+1) → Bool) (i : Fin n) (j : Fin (m+1)) :=
      if j.val ≤ k then v i j else false
    have hobs : observe (m := m) U t k = trunc ∘ observe (m := m) U t k' := by
      funext ω i j
      by_cases h : j.val ≤ k
      · simp [observe,trunc,h,h.trans hk]
      · simp [observe,trunc,h]
    change MeasurableSpace.comap (observe (m := m) U t k) inferInstance ≤
      MeasurableSpace.comap (observe (m := m) U t k') inferInstance
    rw [hobs, ← MeasurableSpace.comap_comp]
    exact MeasurableSpace.comap_mono (measurable_of_finite trunc).comap_le

/-- The exponential count process is a martingale when thresholds are revealed
in decreasing order, and is held constant after the last threshold. -/
theorem uniform_reverse_count_martingale {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {n m : ℕ}
    (U : Fin n → Ω → ℝ) (hm : ∀ i, Measurable (U i)) (hi : iIndepFun U μ)
    (t : ℕ → ℝ) (ht : ∀ k, 0 < t k) (htmono : Antitone t)
    (htstop : ∀ k, t (min k m) = t k)
    (hu : ∀ k i, μ {ω | U i ω < t k} = ENNReal.ofReal (t k))
    {l : ℝ} (hl : 0 < l) :
    ∃ 𝒢 : Filtration ℕ ‹MeasurableSpace Ω›,
      Martingale (fun k ω => (1+l/t k)^(countLT (fun i => U i ω) (t k))) 𝒢 μ := by
  classical
  let f : ℕ → Ω → ℝ := fun k ω => (1+l/t k)^(countLT (fun i => U i ω) (t k))
  let 𝒢 := obsFiltration (m := m) U hm t
  have hadp : Adapted 𝒢 f := by
    intro k
    let j : Fin (m+1) := ⟨min k m, Nat.lt_succ_of_le (min_le_right _ _)⟩
    let lift (v : Fin n → Fin (m+1) → Bool) :=
      (1+l/t k)^((Finset.univ.filter fun i => v i j = true).card)
    have hg : f k = lift ∘ observe (m := m) U t k := by
      funext ω
      unfold f lift countLT
      congr 1
      apply congrArg Finset.card
      apply Finset.filter_congr
      intro i _
      simp [observe, j, htstop]
    rw [hg]
    exact StronglyMeasurable.comp_measurable
      (StronglyMeasurable.of_discrete (f := lift))
      (comap_measurable (observe (m := m) U t k))
  have hint (k : ℕ) : Integrable (f k) μ := by
    apply Integrable.of_bound
      (((hadp k).mono (𝒢.le k)).aestronglyMeasurable) ((1+l/t k)^n)
    filter_upwards with ω
    have hbase : 1 ≤ 1+l/t k := by linarith [div_pos hl (ht k)]
    have hn : countLT (fun i => U i ω) (t k) ≤ n := by
      unfold countLT
      simpa using Finset.card_filter_le (s := (Finset.univ : Finset (Fin n)))
        (p := fun i => U i ω < t k)
    simpa [Real.norm_eq_abs, f, abs_of_nonneg (zero_le_one.trans hbase)] using
      pow_le_pow_right₀ hbase hn
  refine ⟨𝒢,martingale_nat hadp hint ?_⟩
  intro k
  apply condExp_of_finite_fibers μ (observe (m := m) U t k) (obs_measurable U hm t k)
    (f (k+1)) (f k) (hint _) (hint _) (hadp k).aestronglyMeasurable
  intro v
  let C (i : Fin n) := {y : ℝ | ∀ j : Fin (m+1),
    (if j.val ≤ k then decide (y < t j) else false) = v i j}
  have hC : ∀ i, MeasurableSet (C i) := by
    intro i
    rw [show C i = ⋂ j : Fin (m+1), {y : ℝ |
      (if j.val ≤ k then decide (y < t j) else false) = v i j} by ext y; simp [C]]
    apply MeasurableSet.iInter
    intro j
    by_cases hj : j.val ≤ k
    · cases hv : v i j
      · rw [show {y : ℝ | (if j.val ≤ k then decide (y < t j) else false) = false} =
            Ici (t j) by ext y; simp [hj,not_lt]]
        exact measurableSet_Ici
      · rw [show {y : ℝ | (if j.val ≤ k then decide (y < t j) else false) = true} =
            Iio (t j) by ext y; simp [hj]]
        exact measurableSet_Iio
    · cases v i j <;> simp [hj]
  have hcell : ∀ i, C i = Iio (t k) ∨ C i ⊆ Ici (t k) := by
    intro i
    by_cases hh : ∃ z ∈ C i, z < t k
    · obtain ⟨z,hz,hzlt⟩ := hh
      left
      ext y
      change (∀ j : Fin (m+1), (if j.val ≤ k then decide (y < t j) else false) = v i j) ↔ y < t k
      constructor
      · intro hy
        let j : Fin (m+1) := ⟨min k m, Nat.lt_succ_of_le (min_le_right _ _)⟩
        have hE := (hy j).trans (hz j).symm
        simpa [j, min_le_left, htstop, hzlt] using hE
      · intro hy j
        by_cases hj : j.val ≤ k
        · have hzy := hzlt.trans_le (htmono hj)
          have hyy := hy.trans_le (htmono hj)
          simpa [hj,hzy,hyy] using hz j
        · simpa [hj] using hz j
    · right
      intro y hy
      exact le_of_not_gt (fun h => hh ⟨y,hy,h⟩)
  have hpre : observe (m := m) U t k ⁻¹' {v} = {ω | ∀ i, U i ω ∈ C i} := by
    ext ω
    change observe (m := m) U t k ω = v ↔ _
    simp [funext_iff, observe,C]
  rw [hpre]
  exact (reverse_step_cylinder_integral μ U hm hi (ht (k+1)) (htmono (Nat.le_succ k))
    (hu (k+1)) (hu k) (l := l) C hC hcell).symm

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.uniform_reverse_count_martingale
