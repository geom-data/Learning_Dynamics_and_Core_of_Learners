import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.Convex.Quasiconvex
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

open Set Real

namespace LearningDynamicsDKW

/-- Normalized logarithmic exponent in the finite reverse-martingale proof.
Here p is the uniform threshold, and ε is the deviation. -/
noncomputable def logTilt (ε l p : ℝ) : ℝ :=
  log (1+l) - (p+ε) * log (1+l/p)

noncomputable def logR (x : ℝ) : ℝ :=
  ((1+x) * log (1+x) - x) / x^2

private lemma log_lower {x : ℝ} (hx : 0 ≤ x) :
    2*x/(2+x) ≤ log (1+x) := by
  let f := fun x : ℝ => log (1+x) - 2*x/(2+x)
  have hdiff {z : ℝ} (hz : 0 ≤ z) :
      HasDerivAt f (z^2 / ((1+z)*(2+z)^2)) z := by
    have h₁ : HasDerivAt (fun z : ℝ => 1 + z) 1 z :=
      (hasDerivAt_id z).const_add 1
    have h₂ : HasDerivAt (fun z : ℝ => 2 + z) 1 z :=
      (hasDerivAt_id z).const_add 2
    have hden1 : 0 < 1+z := by linarith
    have hden2 : 0 < 2+z := by linarith
    have ha := (h₁.log hden1.ne').sub
      (((hasDerivAt_id z).const_mul (2:ℝ)).div h₂ hden2.ne')
    convert ha using 1
    simp only [id_eq, mul_one]
    field_simp [hden1.ne', hden2.ne']
    ring
  have hm : MonotoneOn f (Ici 0) := by
    apply monotoneOn_of_deriv_nonneg (convex_Ici 0)
    · exact fun z hz => (hdiff hz).continuousAt.continuousWithinAt
    · intro z hz
      exact (hdiff (interior_subset hz)).differentiableAt.differentiableWithinAt
    · intro z hz
      have hz₀ : 0 ≤ z := interior_subset hz
      rw [(hdiff hz₀).deriv]
      positivity
  have h := hm (show (0 : ℝ) ∈ Ici 0 from (show (0 : ℝ) ≤ 0 from le_rfl)) hx hx
  change f 0 ≤ f x at h
  simpa [f, sub_nonneg] using h

private lemma logR_diff {x : ℝ} (hx : 0 < x) :
    HasDerivAt logR ((2*x - (x+2)*log (1+x)) / x^3) x := by
  have h : HasDerivAt (fun z : ℝ => 1+z) 1 x :=
    (hasDerivAt_id x).const_add 1
  have hp : 0 < 1+x := by linarith
  have hh := ((h.mul (h.log hp.ne')).sub (hasDerivAt_id x)).div
    ((hasDerivAt_id x).pow 2) (pow_ne_zero 2 hx.ne')
  convert hh using 1
  simp only [Pi.mul_apply, Pi.sub_apply, Pi.pow_apply, id_eq, one_mul, Nat.reduceSub,
    pow_one, Nat.cast_ofNat, mul_one]
  change (2*x - (x+2)*log (1+x))/x^3 =
    ((log (1+x) + (1+x)*(1/(1+x))-1)*x^2 -
      ((1+x)*log (1+x)-x)*(2*x))/(x^2)^2
  field_simp [hp.ne', hx.ne']
  ring

lemma logR_antitone : AntitoneOn logR (Ioi 0) := by
  apply antitoneOn_of_deriv_nonpos (convex_Ioi 0)
  · exact fun x hx => (logR_diff hx).continuousAt.continuousWithinAt
  · exact fun x hx => (logR_diff (interior_subset hx)).differentiableAt.differentiableWithinAt
  · intro x hx
    have hp : 0 < x := interior_subset hx
    have ht : 0 < 2+x := by linarith
    have hh := (div_le_iff₀ ht).1 (log_lower hp.le)
    rw [(logR_diff hp).deriv]
    exact div_nonpos_of_nonpos_of_nonneg (by linarith) (pow_nonneg hp.le _)

noncomputable def tiltSign (ε l p : ℝ) : ℝ := ε/l - logR (l/p)

lemma tiltSign_antitone (ε : ℝ) {l : ℝ} (hl : 0 < l) :
    AntitoneOn (tiltSign ε l) (Ioi 0) := by
  intro p hp q hq hpq
  have hp' : 0 < p := hp
  have hq' : 0 < q := hq
  unfold tiltSign
  apply sub_le_sub_left
  exact logR_antitone (div_pos hl hq') (div_pos hl hp')
    (div_le_div_of_nonneg_left hl.le hp' hpq)

lemma logTilt_diff (ε : ℝ) {l p : ℝ} (hl : 0 < l) (hp : 0 < p) :
    HasDerivAt (logTilt ε l) (((l/p)^2 / (1+l/p)) * tiltSign ε l p) p := by
  have h₁ := ((hasDerivAt_const p l).div (hasDerivAt_id p) hp.ne').const_add 1
  have h₂ := (hasDerivAt_id p).add_const ε
  have hd : 0 < 1+l/p := by positivity
  have hh := (hasDerivAt_const p (log (1+l))).sub (h₂.mul (h₁.log hd.ne'))
  convert hh using 1
  unfold tiltSign logR
  change ((l/p)^2/(1+l/p))*(ε/l-((1+l/p)*log (1+l/p)-l/p)/(l/p)^2) =
    0 - (1 * log (1+l/p)+(p+ε)*((0*p-l*1)/p^2/(1+l/p)))
  generalize log (1+l/p) = L
  have hsum : l + p ≠ 0 := by linarith
  field_simp [hp.ne', hl.ne', hsum, add_comm p l]
  ring

private lemma tilt_scale_pos {l p : ℝ} (hl : 0 < l) (hp : 0 < p) :
    0 < (l/p)^2/(1+l/p) := by positivity

/-- No fall followed by a rise is possible: the derivative sign is antitone, even
though the derivative itself need not be. -/
theorem logTilt_no_valley (ε : ℝ) {l : ℝ} (hl : 0 < l) {a b c : ℝ}
    (ha : 0 < a) (hab : a ≤ b) (hbc : b ≤ c) :
    min (logTilt ε l a) (logTilt ε l c) ≤ logTilt ε l b := by
  by_contra! h
  have hab' : a < b := lt_of_le_of_ne hab (by intro he; subst b; exact (not_lt_of_ge (min_le_left _ _)) h)
  have hbc' : b < c := lt_of_le_of_ne hbc (by intro he; subst c; exact (not_lt_of_ge (min_le_right _ _)) h)
  have hc0 : 0 < b := ha.trans hab'
  have mvt (x y : ℝ) (hx : 0 < x) (hxy : x < y) :
      ∃ z ∈ Ioo x y, deriv (logTilt ε l) z = (logTilt ε l y - logTilt ε l x)/(y-x) := by
    apply exists_deriv_eq_slope _ hxy
    · exact fun z hz => (logTilt_diff ε hl (hx.trans_le hz.1)).continuousAt.continuousWithinAt
    · exact fun z hz => (logTilt_diff ε hl (hx.trans hz.1)).differentiableAt.differentiableWithinAt
  obtain ⟨j,hj,hj'⟩ := mvt a b ha hab'
  obtain ⟨k,hk,hk'⟩ := mvt b c hc0 hbc'
  have hj0 := ha.trans hj.1
  have hk0 := hc0.trans hk.1
  rw [(logTilt_diff ε hl hj0).deriv] at hj'
  rw [(logTilt_diff ε hl hk0).deriv] at hk'
  have hneg : tiltSign ε l j < 0 := by
    have hn : (l/j)^2/(1+l/j) * tiltSign ε l j < 0 := by
      rw [hj']
      exact div_neg_of_neg_of_pos (sub_neg.mpr (h.trans_le (min_le_left _ _))) (sub_pos.mpr hab')
    by_contra! hh
    exact (not_lt_of_ge (mul_nonneg (tilt_scale_pos hl hj0).le hh)) hn
  have hpos : 0 < tiltSign ε l k := by
    have hp : 0 < (l/k)^2/(1+l/k) * tiltSign ε l k := by
      rw [hk']
      exact div_pos (sub_pos.mpr (h.trans_le (min_le_right _ _))) (sub_pos.mpr hbc')
    exact (mul_pos_iff_of_pos_left (tilt_scale_pos hl hk0)).mp hp
  exact (not_lt_of_ge (tiltSign_antitone ε hl hj0 hk0 (hj.2.trans hk.1).le)) (hneg.trans hpos)

#print axioms logTilt_no_valley
end LearningDynamicsDKW

open Filter
open scoped Topology
namespace LearningDynamicsDKW

lemma logTilt_monotone_before {ε l c : ℝ} (hl : 0 < l) (hc : 0 < c)
    (hs : 0 ≤ tiltSign ε l c) : MonotoneOn (logTilt ε l) (Ioc 0 c) := by
  apply monotoneOn_of_deriv_nonneg (convex_Ioc 0 c)
  · exact fun x hx => (logTilt_diff ε hl hx.1).continuousAt.continuousWithinAt
  · intro x hx
    have hx' : x ∈ Ioc 0 c := interior_subset hx
    exact (logTilt_diff ε hl hx'.1).differentiableAt.differentiableWithinAt
  · intro x hx
    have hx' : x ∈ Ioc 0 c := interior_subset hx
    rw [(logTilt_diff ε hl hx'.1).deriv]
    exact mul_nonneg (tilt_scale_pos hl hx'.1).le
      (hs.trans (tiltSign_antitone ε hl hx'.1 hc hx'.2))

lemma logTilt_antitone_after {ε l c : ℝ} (hl : 0 < l) (hc : 0 < c)
    (hs : tiltSign ε l c ≤ 0) : AntitoneOn (logTilt ε l) (Ici c) := by
  apply antitoneOn_of_deriv_nonpos (convex_Ici c)
  · exact fun x hx => (logTilt_diff ε hl (hc.trans_le hx)).continuousAt.continuousWithinAt
  · intro x hx
    have hx' : x ∈ Ici c := interior_subset hx
    exact (logTilt_diff ε hl (hc.trans_le hx')).differentiableAt.differentiableWithinAt
  · intro x hx
    have hx' : x ∈ Ici c := interior_subset hx
    have hx0 : 0 < x := hc.trans_le hx'
    rw [(logTilt_diff ε hl hx0).deriv]
    exact mul_nonpos_of_nonneg_of_nonpos (tilt_scale_pos hl hx0).le
      ((tiltSign_antitone ε hl hc hx0 hx').trans hs)

/-- The pointwise optimal tilt is positive on the interior of the crossing range. -/
noncomputable def localTilt (ε p : ℝ) : ℝ := ε / (1-ε-p)

private lemma localTilt_pos {ε p : ℝ} (he : 0 < ε) (hp : p < 1-ε) :
    0 < localTilt ε p := div_pos he (sub_pos.mpr hp)

private lemma end_sign {ε a : ℝ} (he : 0 < ε) (ha : 0 < a) (hab : a < 1-ε) :
    ∃ p, a < p ∧ p < 1-ε ∧ tiltSign ε (localTilt ε p) p < 0 := by
  let L := exp (1+ε/a)
  have hL : 0 < L := exp_pos _
  have hstart : max a (1-ε-ε/L) < 1-ε := max_lt hab (by linarith [div_pos he hL])
  obtain ⟨p,hp1,hp2⟩ := exists_between hstart
  have hap : a < p := (le_max_left _ _).trans_lt hp1
  have hp0 := ha.trans hap
  have hpl : L < localTilt ε p := by
    unfold localTilt
    apply (lt_div_iff₀ (sub_pos.mpr hp2)).2
    have h := (le_max_right a (1-ε-ε/L)).trans_lt hp1
    have h' : 1-ε-p < ε/L := by linarith
    have hh := (lt_div_iff₀ hL).1 h'
    nlinarith only [hh]
  let t := localTilt ε p
  have ht : 0 < t := localTilt_pos he hp2
  let x := t/p
  have hx : 0 < x := div_pos ht hp0
  have hxt : t ≤ x := by
    apply (le_div_iff₀ hp0).2
    nlinarith only [mul_le_mul_of_nonneg_left (show p ≤ 1 by linarith) ht.le]
  have hlog : 1+ε/a < log (1+x) := by
    rw [← log_exp (1+ε/a)]
    apply log_lt_log hL
    linarith only [hpl,hxt]
  have hp' : ε < p * (log (1+x)-1) := by
    have hh : ε/a < log (1+x)-1 := by linarith
    have hh' := (div_lt_iff₀ ha).1 hh
    rw [mul_comm] at hh'
    exact hh'.trans_le (mul_le_mul_of_nonneg_right hap.le
      ((div_pos he ha).trans hh).le)
  have hsep : p * (log (1+x)-1) ≤ logR x * t := by
    have hh : p * (log (1+x)-1) ≤ p * (log (1+x)-1+log (1+x)/x) := by
      exact mul_le_mul_of_nonneg_left (le_add_of_nonneg_right
        (div_nonneg (log_nonneg (by linarith)) hx.le)) hp0.le
    have hrewrite : p * (log (1+x)-1+log (1+x)/x) = logR x * t := by
      have ht' : t = x*p := by unfold x; field_simp
      rw [ht']
      unfold logR
      field_simp [hx.ne']
      ring
    exact hh.trans_eq hrewrite
  refine ⟨p,hap,hp2,?_⟩
  change ε/t - logR x < 0
  exact sub_neg.mpr ((div_lt_iff₀ ht).2 (hp'.trans_le hsep))

/-- A common tilt exists on the entire crossing range if it is not a singleton.
At the chosen point it is exactly the pointwise optimal tilt. This avoids
needing a general minimax theorem in the pinned Mathlib. -/
theorem common_tilt_exists {ε a : ℝ} (he : 0 < ε) (ha : 0 < a) (hab : a < 1-ε) :
    ∃ c ∈ Ico a (1-ε), ∀ p ∈ Icc a (1-ε),
      logTilt ε (localTilt ε c) p ≤ logTilt ε (localTilt ε c) c := by
  let f := fun p => tiltSign ε (localTilt ε p) p
  by_cases hz : f a ≤ 0
  · refine ⟨a,⟨le_rfl,hab⟩,fun p hp => ?_⟩
    exact logTilt_antitone_after (localTilt_pos he hab) ha hz
      (show a ∈ Ici a from (show a ≤ a from le_rfl)) (show p ∈ Ici a from hp.1) hp.1
  · obtain ⟨b,hab',hb,hs⟩ := end_sign he ha hab
    have hcont : ContinuousOn f (Icc a b) := by
      intro p hp
      have hp0 : 0 < p := ha.trans_le hp.1
      have hp1 : p < 1-ε := hp.2.trans_lt hb
      have hden : 1-ε-p ≠ 0 := (sub_pos.mpr hp1).ne'
      have hr : localTilt ε p ≠ 0 := (localTilt_pos he hp1).ne'
      have hx : localTilt ε p / p ≠ 0 := (div_pos (localTilt_pos he hp1) hp0).ne'
      have hd' := div_pos (localTilt_pos he hp1) hp0
      have hy : 1 + localTilt ε p / p ≠ 0 := (by linarith : 0 < 1+localTilt ε p/p).ne'
      apply ContinuousAt.continuousWithinAt
      change ContinuousAt (fun z => ε / (ε/(1-ε-z)) -
        ((1+(ε/(1-ε-z))/z)*log (1+(ε/(1-ε-z))/z)-(ε/(1-ε-z))/z)
          / (((ε/(1-ε-z))/z)^2)) p
      dsimp [localTilt] at hr hx hy
      fun_prop (disch := first | exact hden | exact hp0.ne' | exact hr | exact pow_ne_zero _ hx | exact hy)
    have him := intermediate_value_Icc' hab'.le hcont
    have hmem : 0 ∈ Icc (f b) (f a) := ⟨hs.le,(lt_of_not_ge hz).le⟩
    obtain ⟨c,hc,hzero⟩ := him hmem
    have hc0 : 0 < c := ha.trans_le hc.1
    have hc1 : c < 1-ε := hc.2.trans_lt hb
    have hl := localTilt_pos he hc1
    have hz' : tiltSign ε (localTilt ε c) c = 0 := hzero
    refine ⟨c,⟨hc.1,hc1⟩,fun p hp => ?_⟩
    rcases le_total p c with hpc | hcp
    · exact logTilt_monotone_before hl hc0 hz'.ge
        ⟨ha.trans_le hp.1,hpc⟩ ⟨hc0,le_rfl⟩ hpc
    · exact logTilt_antitone_after hl hc0 hz'.le
        (show c ∈ Ici c from (show c ≤ c from le_rfl)) (show p ∈ Ici c from hcp) hcp

#print axioms common_tilt_exists
end LearningDynamicsDKW
