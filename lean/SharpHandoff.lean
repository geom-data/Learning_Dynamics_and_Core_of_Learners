import CommonTilt
import Pinsker
import Mathlib.Probability.Martingale.OptionalStopping

open Set Real MeasureTheory
open scoped ENNReal NNReal

namespace LearningDynamicsDKW

/-- A single exponential tilt attains the quadratic exponent simultaneously
for the whole non-singleton interval of uniform thresholds. -/
theorem common_tilt_quadratic {ε a : ℝ} (he : 0 < ε) (ha : 0 < a) (hab : a < 1-ε) :
    ∃ l > 0, ∀ p ∈ Icc a (1-ε), logTilt ε l p ≤ -2 * ε^2 := by
  obtain ⟨c,hc,hmax⟩ := common_tilt_exists he ha hab
  have hc0 : 0 < c := ha.trans_le hc.1
  have hc1 : c+ε < 1 := by linarith [hc.2]
  refine ⟨localTilt ε c,div_pos he (sub_pos.mpr hc.2),fun p hp => (hmax p hp).trans ?_⟩
  have hh := reverseTilt_le_quadratic hc0 (show c < c+ε by linarith) hc1
  dsimp only at hh
  unfold logTilt localTilt
  have heq : (c+ε-c)/(1-(c+ε)) = ε/(1-ε-c) := by
    congr 1 <;> ring
  rw [heq, show c+ε-c=ε by ring] at hh
  exact hh

/-- Converts the common logarithmic exponent into the pathwise event inclusion. -/
theorem common_tilt_crosses {ε l t : ℝ} (hl : 0 < l) (ht : 0 < t)
    (hbound : logTilt ε l t ≤ -2*ε^2) {n N : ℕ}
    (hcount : (n : ℝ)*(t+ε) ≤ N) :
    exp ((n : ℝ)*log (1+l)+2*(n : ℝ)*ε^2) ≤ (1+l/t)^N := by
  have hbase : 0 < 1+l/t := by positivity
  have hlog : 0 ≤ log (1+l/t) := log_nonneg (by linarith [div_pos hl ht])
  have h1 := mul_le_mul_of_nonneg_left hbound (Nat.cast_nonneg n)
  have h2 := mul_le_mul_of_nonneg_right hcount hlog
  unfold logTilt at h1
  calc
    _ ≤ exp ((N : ℝ) * log (1+l/t)) := exp_le_exp.mpr (by nlinarith only [h1,h2])
    _ = _ := by rw [exp_nat_mul, exp_log hbase]

/-- The finite Doob step. The probabilistic obligation that remains is to prove
the reverse process is a submartingale and has the stated terminal mean. -/
theorem finite_crossing_of_reverse_submartingale {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsFiniteMeasure μ] {n m : ℕ} {ε a : ℝ}
    (he : 0 < ε) (ha : 0 < a) (hab : a < 1-ε)
    (grid : ℕ → ℝ) (hposgrid : ∀ k, 0 < grid k) (hgrid : ∀ k ≤ m, grid k ∈ Icc a (1-ε))
    (count : ℕ → Ω → ℕ)
    (hprocess : ∀ l > 0, ∃ 𝒢 : Filtration ℕ ‹MeasurableSpace Ω›,
      Submartingale (fun k x => (1+l/grid k)^(count k x)) 𝒢 μ ∧
      (∫ ω, (1+l/grid m)^(count m ω) ∂μ) ≤ exp ((n : ℝ)*log (1+l))) :
    μ {ω | ∃ k ≤ m, (n : ℝ)*(grid k+ε) ≤ count k ω} ≤
      ENNReal.ofReal (exp (-2*(n : ℝ)*ε^2)) := by
  obtain ⟨l,hl,hbound⟩ := common_tilt_quadratic he ha hab
  obtain ⟨𝒢,hsub,hmean⟩ := hprocess l hl
  let f : ℕ → Ω → ℝ := fun k x => (1+l/grid k)^(count k x)
  let r := (n : ℝ)*log (1+l) + 2*(n : ℝ)*ε^2
  let A : ℝ≥0 := ⟨exp r, (exp_pos _).le⟩
  have hnon_all : 0 ≤ f := by
    intro k x
    have hpos := hposgrid k
    dsimp [f]
    positivity
  let E := {ω | (A : ℝ) ≤ (Finset.range (m+1)).sup' Finset.nonempty_range_add_one fun k => f k ω}
  have hsubE : {ω | ∃ k ≤ m, (n : ℝ)*(grid k+ε) ≤ count k ω} ⊆ E := by
    rintro ω ⟨k,hk,hc⟩
    change (A : ℝ) ≤ (Finset.range (m+1)).sup' Finset.nonempty_range_add_one (fun k => f k ω)
    rw [Finset.le_sup'_iff]
    refine ⟨k,Finset.mem_range.2 (Nat.lt_succ_iff.2 hk),?_⟩
    exact common_tilt_crosses hl (ha.trans_le (hgrid k hk).1) (hbound _ (hgrid k hk)) hc
  have hD : (A : ℝ≥0∞) * μ E ≤ ENNReal.ofReal (∫ ω in E, f m ω ∂μ) :=
    maximal_ineq hsub hnon_all m
  have hs := setIntegral_le_integral (s := E) (hsub.integrable m)
    (Filter.Eventually.of_forall (hnon_all m))
  have hupper : (A : ℝ≥0∞) * μ E ≤ ENNReal.ofReal (exp ((n : ℝ)*log (1+l))) :=
    hD.trans (ENNReal.ofReal_le_ofReal (hs.trans hmean))
  have hfactor : (A : ℝ≥0∞) * ENNReal.ofReal (exp (-2*(n : ℝ)*ε^2)) =
      ENNReal.ofReal (exp ((n : ℝ)*log (1+l))) := by
    have hcoe : (A : ℝ≥0∞) = ENNReal.ofReal (exp r) :=
      (ENNReal.ofReal_eq_coe_nnreal (exp_pos r).le).symm
    rw [hcoe, ← ENNReal.ofReal_mul (exp_pos r).le, ← exp_add]
    congr 2
    unfold r
    ring
  rw [← hfactor] at hupper
  have hA : (A : ℝ≥0∞) ≠ 0 := (ENNReal.coe_pos.mpr (exp_pos r)).ne'
  exact (measure_mono hsubE).trans ((ENNReal.mul_le_mul_left hA ENNReal.coe_ne_top).mp hupper)

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.common_tilt_quadratic
#print axioms LearningDynamicsDKW.finite_crossing_of_reverse_submartingale

namespace LearningDynamicsDKW

/-- The single-threshold endpoint q = 1 can achieve the same exponent to
arbitrary accuracy by a finite positive tilt. -/
theorem endpoint_tilt_approx {ε η : ℝ} (he : 0 < ε) (he1 : ε < 1) (hη : 0 < η) :
    ∃ l > 0, logTilt ε l (1-ε) ≤ -2*ε^2 + η := by
  let p := 1-ε
  let l := 1/η
  have hp : 0 < p := sub_pos.mpr he1
  have hp1 : p < 1 := by dsimp [p]; linarith
  have hl : 0 < l := div_pos zero_lt_one hη
  refine ⟨l,hl,?_⟩
  have hsum : 0 < p+l := by positivity
  have hdiv : 0 < 1+l/p := by positivity
  have h₁ : 1+l > 0 := by positivity
  have hratio : (1+l)/(1+l/p) = p * ((1+l)/(p+l)) := by
    field_simp [hp.ne', hdiv.ne', hsum.ne']
  have hlog : log ((1+l)/(p+l)) ≤ η := by
    calc
      _ ≤ (1+l)/(p+l)-1 := log_le_sub_one_of_pos (div_pos h₁ hsum)
      _ = (1-p)/(p+l) := by field_simp [hsum.ne']; ring
      _ ≤ 1/l := by
        apply (div_le_div_iff₀ hsum hl).2
        nlinarith [mul_pos hp hl]
      _ = η := by simp [l, one_div]
  have hpins := bernoulli_pinsker_of_le hp hp1.le hp1 (le_refl (1:ℝ))
  have hkl : bernoulliKL 1 p = -log p := by simp [bernoulliKL]
  rw [hkl] at hpins
  change logTilt ε l p ≤ _
  unfold logTilt
  rw [show p+ε=1 by dsimp [p]; ring, one_mul, ← log_div h₁.ne' hdiv.ne', hratio,
    log_mul hp.ne' (div_pos h₁ hsum).ne']
  have heq : (1-p)^2=ε^2 := by dsimp [p]; ring
  rw [heq] at hpins
  linarith

#print axioms endpoint_tilt_approx

end LearningDynamicsDKW
