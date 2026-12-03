import Mathlib.Analysis.SpecialFunctions.BinaryEntropy
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Data.Nat.Choose.Sum

open scoped BigOperators

open Set Real

namespace LearningDynamicsDKW

/-- Binary relative entropy for interior reference parameter p and q in [0,1].
The entropy formulation implements the 0 log 0 convention at q = 0, 1. -/
noncomputable def bernoulliKL (q p : ℝ) : ℝ :=
  -binEntropy q - q * log p - (1 - q) * log (1 - p)

private noncomputable def g (q : ℝ) := -binEntropy q - 2 * q ^ 2
private noncomputable def g' (q : ℝ) := log q - log (1 - q) - 4 * q
private noncomputable def g'' (q : ℝ) := 1 / q + 1 / (1 - q) - 4

private lemma g_diff {q : ℝ} (h0 : 0 < q) (h1 : q < 1) :
    HasDerivAt g (g' q) q := by
  have h := ((hasDerivAt_binEntropy h0.ne' h1.ne).neg).sub
    (((hasDerivAt_id q).pow 2).const_mul (2 : ℝ))
  convert h using 1
  unfold g'
  simp only [id_eq]
  ring

private lemma g'_diff {q : ℝ} (h0 : 0 < q) (h1 : q < 1) :
    HasDerivAt g' (g'' q) q := by
  have h₁ := ((hasDerivAt_const q (1 : ℝ)).sub (hasDerivAt_id q)).log
    (sub_ne_zero.mpr h1.ne')
  have h₂ := ((hasDerivAt_id q).log h0.ne').sub h₁
  have h₃ := h₂.sub ((hasDerivAt_id q).const_mul (4 : ℝ))
  convert h₃ using 1
  unfold g''
  simp only [id_eq, Pi.sub_apply]
  ring

private lemma g''_nonneg {q : ℝ} (h0 : 0 < q) (h1 : q < 1) :
    0 ≤ g'' q := by
  have hp : 0 < q * (1-q) := mul_pos h0 (sub_pos.mpr h1)
  have h : g'' q = (1 - 2*q)^2 / (q * (1-q)) := by
    unfold g''
    field_simp [h0.ne', (sub_pos.mpr h1).ne']
    ring
  rw [h]
  exact div_nonneg (sq_nonneg _) hp.le

private lemma g_convex : ConvexOn ℝ (Icc 0 1) g := by
  apply convexOn_of_hasDerivWithinAt2_nonneg
    (f' := g') (f'' := g'') (convex_Icc 0 1)
  · unfold g
    exact (binEntropy_continuous.neg.sub (continuous_const.mul (continuous_id.pow 2))).continuousOn
  all_goals
    intro q hq
    rw [interior_Icc] at hq
  · exact (g_diff hq.1 hq.2).hasDerivWithinAt
  · exact (g'_diff hq.1 hq.2).hasDerivWithinAt
  · exact g''_nonneg hq.1 hq.2

/-- One-sided Bernoulli Pinsker inequality, including q = 1. Natural logarithms. -/
theorem bernoulli_pinsker_of_le {p q : ℝ} (hp : 0 < p) (hpq : p ≤ q)
    (hp1 : p < 1) (hq : q ≤ 1) : 2*(q-p)^2 ≤ bernoulliKL q p := by
  have hprob : p ∈ Icc (0 : ℝ) 1 := ⟨hp.le, hp1.le⟩
  have hqprob : q ∈ Icc (0 : ℝ) 1 := ⟨hp.le.trans hpq, hq⟩
  have hb : binEntropy p = -p*log p - (1-p)*log (1-p) := by
    rw [binEntropy_eq_negMulLog_add_negMulLog_one_sub]
    unfold negMulLog
    ring
  have hkl : g q - g p - g' p * (q-p) = bernoulliKL q p - 2*(q-p)^2 := by
    unfold g g' bernoulliKL
    rw [hb]
    ring
  rcases eq_or_lt_of_le hpq with rfl | hlt
  · simp [bernoulliKL, hb]
  · have step := g_convex.le_slope_of_hasDerivAt hprob hqprob hlt (g_diff hp hp1)
    rw [slope_def_field] at step
    have h := (le_div_iff₀ (sub_pos.mpr hlt)).mp step
    linarith

/-- Binary Pinsker on both sides of the reference probability. -/
theorem bernoulli_pinsker {p q : ℝ} (hp : 0 < p) (hp1 : p < 1)
    (hq0 : 0 ≤ q) (hq1 : q ≤ 1) : 2*(q-p)^2 ≤ bernoulliKL q p := by
  by_cases h : p ≤ q
  · exact bernoulli_pinsker_of_le hp h hp1 hq1
  · have hh := bernoulli_pinsker_of_le (sub_pos.mpr hp1)
      (sub_le_sub_left (le_of_not_ge h) 1) (by linarith : 1-p < 1)
      (by linarith : 1-q ≤ 1)
    have he : bernoulliKL (1-q) (1-p) = bernoulliKL q p := by
      unfold bernoulliKL
      rw [binEntropy_one_sub]
      simp only [sub_sub_cancel]
      ring
    rw [he] at hh
    nlinarith

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.bernoulli_pinsker

namespace LearningDynamicsDKW
open Real

/-- The finite optimal tilt from the scalar step of the reverse-martingale proof,
for a crossing proportion q strictly below 1. -/
theorem reverseTilt_value {p q : ℝ} (hp : 0 < p) (hpq : p < q) (hq : q < 1) :
    let l := (q-p)/(1-q)
    log (1+l) - q*log (1+l/p) = -bernoulliKL q p := by
  let l := (q-p)/(1-q)
  change log (1+l) - q*log (1+l/p) = -bernoulliKL q p
  have hnq : (1-q) ≠ 0 := (sub_pos.mpr hq).ne'
  have hnp : (1-p) ≠ 0 := (sub_pos.mpr (hpq.trans hq)).ne'
  have hq0 : 0 < q := hp.trans hpq
  have hA : 1+l = (1-p)/(1-q) := by
    unfold l
    field_simp [hnq]
    ring
  have hB : 1+l/p = (q*(1-p))/(p*(1-q)) := by
    unfold l
    field_simp [hnq,hp.ne']
    ring
  rw [hA,hB,log_div hnp hnq,
    log_div (mul_ne_zero hq0.ne' hnp) (mul_ne_zero hp.ne' hnq),
    log_mul hq0.ne' hnp, log_mul hp.ne' hnq]
  unfold bernoulliKL
  rw [binEntropy_eq_negMulLog_add_negMulLog_one_sub]
  unfold negMulLog
  ring

theorem reverseTilt_le_quadratic {p q : ℝ} (hp : 0 < p) (hpq : p < q) (hq : q < 1) :
    let l := (q-p)/(1-q)
    log (1+l) - q*log (1+l/p) ≤ -2*(q-p)^2 := by
  dsimp only
  rw [reverseTilt_value hp hpq hq]
  have h := bernoulli_pinsker_of_le hp hpq.le (hpq.trans hq) hq.le
  linarith

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.reverseTilt_le_quadratic

namespace LearningDynamicsDKW

/-- The binomial generating function needed for a single reverse thinning step.
This is a finite-sum calculation, not the probabilistic conditional law. -/
theorem reverseThinning_binomial_moment (m : ℕ) {a b lam : ℝ} (ha : a ≠ 0) (hb : b ≠ 0) :
    ∑ k ∈ Finset.range (m+1), (Nat.choose m k : ℝ) * (a/b)^k *
      (1-a/b)^(m-k) * (1+lam/a)^k = (1+lam/b)^m := by
  have hh : a/b * (1+lam/a) + (1-a/b) = 1+lam/b := by
    field_simp [ha,hb]
    ring
  rw [← hh, add_pow]
  apply Finset.sum_congr rfl
  intro k _
  rw [mul_pow]
  ring

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.reverseThinning_binomial_moment
