import Mathlib.Analysis.SpecialFunctions.BinaryEntropy
import Mathlib.Analysis.Convex.Integral
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Measure.ProbabilityMeasure
import Mathlib.Analysis.Calculus.Deriv.Add

/-!
# Laws of Learning Dynamics and the Core of Learners
Jung and Lau, arXiv:2602.05026v2. The paper-to-Lean map states which
parts of each result are verified and where the hypotheses differ.
-/

open Set Filter MeasureTheory
open scoped BigOperators ENNReal Topology
noncomputable section
open Classical

namespace LearningDynamics

structure Law (n : ℕ) where
  prob : Fin n → ℝ
  nonneg : ∀ i, 0 ≤ prob i
  total : ∑ i, prob i = 1

@[ext] theorem Law.ext_prob {n : ℕ} {p q : Law n} (h : p.prob = q.prob) : p = q := by
  cases p
  cases q
  cases h
  rfl

theorem Law.le_one {n : ℕ} (p : Law n) (i : Fin n) : p.prob i ≤ 1 := by
  rw [← p.total]
  exact Finset.single_le_sum (fun j _ => p.nonneg j) (Finset.mem_univ i)

def atom {n : ℕ} (i j : Fin n) : ℝ := if j = i then 1 else 0

def Law.point {n : ℕ} (i : Fin n) : Law n :=
  ⟨atom i, fun j => by simp [atom]; split <;> norm_num, by simp [atom]⟩

def entropyRaw {n : ℕ} (p : Fin n → ℝ) : ℝ :=
  ∑ i, Real.negMulLog (p i)

def entropy {n : ℕ} (p : Law n) : ℝ := entropyRaw p.prob / Real.log n

def crossEntropy {n : ℕ} (truth p : Law n) : ℝ :=
  -(∑ i, truth.prob i * Real.log (p.prob i)) / Real.log n

def logLoss {n : ℕ} (p : Law n) (t : Fin n) : ℝ :=
  -Real.log (p.prob t) / Real.log n

/-- At a zero true-class probability the extended loss is infinite,
not the value of Lean's real logarithm at zero. -/
def extendedLoss {n : ℕ} (p : Law n) (t : Fin n) : ℝ≥0∞ :=
  if p.prob t = 0 then ∞ else ENNReal.ofReal (logLoss p t)

@[simp] theorem crossEntropy_point {n : ℕ} (p : Law n) (t : Fin n) :
    crossEntropy (.point t) p = logLoss p t := by
  simp [crossEntropy, logLoss, Law.point, atom, ite_mul]

private theorem log_card_pos {n : ℕ} (hn : 2 ≤ n) : 0 < Real.log (n : ℝ) :=
  Real.log_pos (by exact_mod_cast (show 1 < n by omega))

theorem entropy_nonneg {n : ℕ} (hn : 2 ≤ n) (p : Law n) : 0 ≤ entropy p :=
  div_nonneg (Finset.sum_nonneg (fun i _ => Real.negMulLog_nonneg (p.nonneg i) (p.le_one i)))
    (log_card_pos hn).le

private theorem meanNegMulLog {I : Type*} (A : Finset I) (p : I → ℝ)
    (hA : A.Nonempty) (hp : ∀ i ∈ A, 0 ≤ p i) :
    (∑ i ∈ A, Real.negMulLog (p i)) ≤ (A.card : ℝ) *
      Real.negMulLog ((∑ i ∈ A, p i) / A.card) := by
  have hc : 0 < (A.card : ℝ) := by exact_mod_cast hA.card_pos
  have hsum : ∑ _i ∈ A, (A.card : ℝ)⁻¹ = 1 := by
    simp [hc.ne']
  have h := Real.concaveOn_negMulLog.le_map_sum (t := A) (w := fun _ => (A.card : ℝ)⁻¹)
    (p := p) (fun _ _ => inv_nonneg.mpr hc.le) hsum hp
  simp only [smul_eq_mul, ← div_eq_inv_mul, ← Finset.sum_div] at h
  exact (div_le_iff₀ hc).mp h |>.trans_eq (mul_comm _ _)

theorem entropy_le_one {n : ℕ} (hn : 2 ≤ n) (p : Law n) : entropy p ≤ 1 := by
  classical
  have h₀ : 0 < (n : ℝ) := by positivity
  have hne : Nonempty (Fin n) := ⟨⟨0,by omega⟩⟩
  have h := meanNegMulLog Finset.univ p.prob Finset.univ_nonempty (fun i _ => p.nonneg i)
  simp only [Finset.card_univ, Fintype.card_fin, p.total] at h
  have he : (n : ℝ) * Real.negMulLog (1 / (n : ℝ)) = Real.log n := by
    rw [Real.negMulLog, Real.log_div one_ne_zero h₀.ne', Real.log_one]
    field_simp
    ring
  rw [he] at h
  unfold entropy
  exact (div_le_iff₀ (log_card_pos hn)).mpr (by simpa [entropyRaw] using h)

private theorem negMulLog_scaled {q c : ℝ} (hq : 0 ≤ q) (hc : 0 < c) :
    c * Real.negMulLog (q/c) = Real.negMulLog q + q * Real.log c := by
  rcases eq_or_lt_of_le hq with h | h
  · subst q; simp
  · rw [Real.negMulLog, Real.negMulLog, Real.log_div h.ne' hc.ne']
    field_simp
    ring

/-- The sharp fixed-true-coordinate entropy bound (the first step of 2.7). -/
theorem entropy_le_qary {n : ℕ} (hn : 2 ≤ n) (p : Law n) (t : Fin n) :
    entropy p ≤ Real.qaryEntropy n (1-p.prob t) / Real.log n := by
  classical
  let A := (Finset.univ : Finset (Fin n)).erase t
  have hAcard : A.card = n-1 := by simp [A, Finset.card_erase_of_mem]
  have hA : A.Nonempty := Finset.card_pos.mp (by rw [hAcard]; omega)
  have hAn : (A.card : ℝ) = (n : ℝ)-1 := by
    rw [hAcard,Nat.cast_sub (by omega)]
    norm_num
  have hp : ∑ i ∈ A, p.prob i = 1-p.prob t := by
    apply eq_sub_of_add_eq
    rw [Finset.sum_erase_add _ _ (Finset.mem_univ t), p.total]
  have hs := meanNegMulLog A p.prob hA (fun i _ => p.nonneg i)
  have hscaled := negMulLog_scaled (sub_nonneg.mpr (p.le_one t))
    (show 0 < (A.card : ℝ) by exact_mod_cast hA.card_pos)
  rw [hp,hscaled,hAn] at hs
  unfold entropy entropyRaw
  apply div_le_div_of_nonneg_right _ (log_card_pos hn).le
  rw [← Finset.sum_erase_add _ _ (Finset.mem_univ t)]
  change (∑ i ∈ A, Real.negMulLog (p.prob i)) + Real.negMulLog (p.prob t) ≤ _
  unfold Real.qaryEntropy
  rw [Real.binEntropy_eq_negMulLog_add_negMulLog_one_sub]
  have he : 1-(1-p.prob t)=p.prob t := by ring
  rw [he, Int.cast_sub, Int.cast_natCast, Int.cast_one]
  linarith

/-- The uncovered-domain cost used for both kinds of loss. -/
def withUncovered {X : Type*} (S : Set X) (f : X → ℝ) (x : X) : ℝ :=
  if x ∈ S then f x else 1

structure Model (X Y : Type*) [TopologicalSpace X] [MeasurableSpace X]
    (truth : X → Y) where
  domain : Set X
  measurable_domain : MeasurableSet domain
  width : ℕ
  labels : Fin width ↪ Y
  reprDim : ℕ
  coordinates : domain → (Fin reprDim → ℝ)
  continuous_coordinates : Continuous coordinates
  measurable_coordinates : Measurable coordinates
  decision : (Fin reprDim → ℝ) → Law width
  continuous_decision : ContinuousOn (fun z => (decision z).prob) (Set.range coordinates)
  truth_in_target : ∀ x : domain, truth x.val ∈ Set.range labels

def totalEntropy {X : Type*} [MeasurableSpace X] (μ : Measure X)
    (S : Set X) (h : X → ℝ) : ℝ :=
  (∫ x in S, h x ∂μ) + μ.real Sᶜ

def Successful (loss : ℕ → ℝ) : Prop := Tendsto loss atTop (𝓝 0)

structure LearningProcess {X : Type*} [MeasurableSpace X] where
  domain : ℕ → Set X
  measurable_domain : ∀ n, MeasurableSet (domain n)
  increasing : Monotone domain
  loss : ℕ → ℝ
  decreasing : StrictAnti loss

def LearningProcess.successful {X : Type*} [MeasurableSpace X]
    (P : LearningProcess (X := X)) : Prop := Successful P.loss

end LearningDynamics

namespace LearningDynamics

def movingEntropy {n : ℕ} (p q : Law n) (s : ℝ) : ℝ :=
  (∑ i, Real.negMulLog (p.prob i + s * (q.prob i - p.prob i))) / Real.log n

private theorem movingCoordinateDerivative {a d : ℝ} :
    HasDerivAt (fun s : ℝ => a + s*d) d 0 := by
  simpa using (hasDerivAt_id (0 : ℝ)).mul_const d |>.const_add a

/-- Pointwise conservation identity, including the simplex tangent cancellation. -/
theorem entropy_conservation_derivative {n : ℕ} (p q : Law n)
    (h : ∀ i, 0 < p.prob i ∨ q.prob i = 0) :
    HasDerivAt (movingEntropy p q) (crossEntropy q p - entropy p) 0 := by
  have hc (i : Fin n) :
      HasDerivAt (fun s : ℝ => Real.negMulLog (p.prob i + s*(q.prob i-p.prob i)))
        ((-Real.log (p.prob i)-1)*(q.prob i-p.prob i)) 0 := by
    by_cases hz : p.prob i = 0
    · have hq : q.prob i = 0 := (h i).resolve_left (by rw [hz]; exact lt_irrefl _)
      simpa [hz,hq] using (hasDerivAt_const (0 : ℝ) (0 : ℝ))
    · have h₀ : p.prob i + (0 : ℝ)*(q.prob i-p.prob i) = p.prob i := by ring
      have hg := Real.hasDerivAt_negMulLog (show p.prob i + (0 : ℝ) * (q.prob i-p.prob i) ≠ 0 by
        simpa using hz)
      simpa only [h₀, Function.comp_def] using hg.comp (0 : ℝ) movingCoordinateDerivative
  have hsum := HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => hc i)
  have hs :
      (∑ i, (-Real.log (p.prob i)-1)*(q.prob i-p.prob i)) =
        -(∑ i, q.prob i * Real.log (p.prob i)) - entropyRaw p.prob := by
    have hterm (i : Fin n) :
        (-Real.log (p.prob i)-1)*(q.prob i-p.prob i) =
        (-(q.prob i * Real.log (p.prob i)) - Real.negMulLog (p.prob i)) +
          (p.prob i - q.prob i) := by
      simp only [Real.negMulLog]
      ring
    simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_neg_distrib,
      p.total, q.total, sub_self, add_zero, entropyRaw]
  have hv : (∑ i, (-Real.log (p.prob i)-1)*(q.prob i-p.prob i)) / Real.log n =
      crossEntropy q p - entropy p := by rw [hs, sub_div]; rfl
  rw [← hv]
  exact hsum.div_const _

theorem model_conservation {X : Type*} [MeasurableSpace X] {n : ℕ}
    (μ : Measure X) (S : Set X) (p q : X → Law n)
    (hp : ∀ᵐ x ∂μ.restrict S, ∀ i, 0 < (p x).prob i)
    (he : IntegrableOn (fun x => entropy (p x)) S μ)
    (hc : IntegrableOn (fun x => crossEntropy (q x) (p x)) S μ) :
    (∫ x in S, deriv (movingEntropy (p x) (q x)) 0 ∂μ) =
      totalEntropy μ S (fun x => crossEntropy (q x) (p x)) -
        totalEntropy μ S (fun x => entropy (p x)) := by
  rw [integral_congr_ae (hp.mono (fun x hx => (entropy_conservation_derivative (p x) (q x) (fun i => Or.inl (hx i))).deriv))]
  rw [integral_sub hc he]
  unfold totalEntropy
  ring

def average {m n : ℕ} (hm : 0 < m) (pred : Fin m → Law n) : Law n where
  prob a := (∑ i, (pred i).prob a) / m
  nonneg a := div_nonneg (Finset.sum_nonneg (fun i _ => (pred i).nonneg a)) (by positivity)
  total := by
    rw [← Finset.sum_div, Finset.sum_comm]
    simp only [Law.total, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    exact div_self (by exact_mod_cast hm.ne')

def averageValue {m : ℕ} (v : Fin m → ℝ) : ℝ := (∑ i, v i) / m

def js {m n : ℕ} (hm : 0 < m) (pred : Fin m → Law n) : ℝ :=
  entropy (average hm pred) - averageValue (fun i => entropy (pred i))

def rjsTruth {m n : ℕ} (hm : 0 < m) (q : Law n) (pred : Fin m → Law n) : ℝ :=
  averageValue (fun i => crossEntropy q (pred i)) - crossEntropy q (average hm pred)

def jsAlong {m n : ℕ} (hm : 0 < m) (q : Law n) (pred : Fin m → Law n) (s : ℝ) : ℝ :=
  movingEntropy (average hm pred) q s - averageValue (fun i => movingEntropy (pred i) q s)

/-- The JS conservation law, for predictions whose support contains the truth support.
Affinity of averaging identifies the two lines used in this expression. -/
theorem js_conservation_derivative {m n : ℕ} (hm : 0 < m) (q : Law n) (pred : Fin m → Law n)
    (hp : ∀ i a, 0 < (pred i).prob a ∨ q.prob a = 0) :
    HasDerivAt (jsAlong hm q pred) (-(js hm pred + rjsTruth hm q pred)) 0 := by
  have hmean (a : Fin n) : 0 < (average hm pred).prob a ∨ q.prob a = 0 := by
    by_cases hz : q.prob a = 0
    · exact Or.inr hz
    · left
      change 0 < (∑ i, (pred i).prob a) / m
      refine div_pos ?_ (by positivity)
      have hne : Nonempty (Fin m) := ⟨⟨0,hm⟩⟩
      exact Finset.sum_pos (fun i _ => (hp i a).resolve_right hz) Finset.univ_nonempty
  have he := entropy_conservation_derivative (average hm pred) q hmean
  have hs := HasDerivAt.fun_sum (u := Finset.univ)
    (fun i _ => entropy_conservation_derivative (pred i) q (hp i))
  convert he.sub (hs.div_const (m : ℝ)) using 1
  unfold js rjsTruth averageValue
  rw [Finset.sum_sub_distrib, sub_div]
  ring

theorem js_nonneg {m n : ℕ} (hm : 0 < m) (hn : 2 ≤ n) (pred : Fin m → Law n) :
    0 ≤ js hm pred := by
  have hne : Nonempty (Fin m) := ⟨⟨0,hm⟩⟩
  have h (a : Fin n) := meanNegMulLog Finset.univ (fun i => (pred i).prob a)
    Finset.univ_nonempty (fun i _ => (pred i).nonneg a)
  have hh := Finset.sum_le_sum (s := (Finset.univ : Finset (Fin n))) (fun a _ => h a)
  simp only [Finset.card_univ,Fintype.card_fin, ← Finset.mul_sum] at hh
  rw [Finset.sum_comm] at hh
  unfold js averageValue entropy entropyRaw
  apply sub_nonneg.mpr
  rw [← Finset.sum_div, div_right_comm]
  apply div_le_div_of_nonneg_right _ (log_card_pos hn).le
  apply (div_le_iff₀ (show 0 < (m : ℝ) by positivity)).mpr
  simpa [average,mul_comm] using hh

theorem js_le_meanEntropy {m n : ℕ} (hm : 0 < m) (hn : 2 ≤ n) (pred : Fin m → Law n) :
    js hm pred ≤ entropy (average hm pred) := by
  apply sub_le_self
  exact div_nonneg (Finset.sum_nonneg (fun i _ => entropy_nonneg hn (pred i))) (by positivity)

end LearningDynamics

namespace LearningDynamics

def tailMass (n : ℕ) (u : ℝ) : ℝ :=
  1 - Real.exp (-Real.log n * min u 1)

def omegaBound (n : ℕ) (u : ℝ) : ℝ :=
  Real.qaryEntropy n (tailMass n u) / Real.log n

private theorem logLoss_nonneg {n : ℕ} (hn : 2 ≤ n) (p : Law n) (t : Fin n) :
    0 ≤ logLoss p t :=
  div_nonneg (neg_nonneg.mpr (Real.log_nonpos (p.nonneg t) (p.le_one t))) (log_card_pos hn).le

private theorem tailMass_range {n : ℕ} (hn : 2 ≤ n) {u : ℝ} (hu : 0 ≤ u) :
    tailMass n u ∈ Icc 0 (1-1/(n : ℝ)) := by
  have hl := log_card_pos hn
  have hn₀ : 0 < (n : ℝ) := by positivity
  have hm : 0 ≤ min u 1 := le_min hu zero_le_one
  have hex : Real.exp (-Real.log (n : ℝ)) = 1/(n : ℝ) := by
    rw [Real.exp_neg, Real.exp_log hn₀, one_div]
  constructor
  · unfold tailMass
    have he := Real.exp_le_exp.mpr (show -Real.log (n : ℝ)*min u 1 ≤ 0 from
      mul_nonpos_of_nonpos_of_nonneg (by linarith) hm)
    rw [Real.exp_zero] at he
    linarith
  · unfold tailMass
    rw [← hex]
    apply sub_le_sub_left _ _
    apply Real.exp_le_exp.mpr
    have h := mul_le_mul_of_nonpos_left (min_le_right u 1) (neg_nonpos.mpr hl.le)
    simpa using h

private theorem tailMass_concave {n : ℕ} (hn : 2 ≤ n) :
    ConcaveOn ℝ (Ici 0) (tailMass n) := by
  have hc : ConvexOn ℝ (Ici (0 : ℝ)) (fun s => Real.exp (-Real.log n * s)) := by
    refine ⟨convex_Ici _,fun x _ y _ a b ha hb hab => ?_⟩
    have e := convexOn_exp.2 (Set.mem_univ (-Real.log n*x))
      (Set.mem_univ (-Real.log n*y)) ha hb hab
    simp only [smul_eq_mul] at e ⊢
    convert e using 2
    ring
  have hg := (concaveOn_const (c := (1 : ℝ)) (convex_Ici (0 : ℝ))).sub hc
  have hh := hg.inf (concaveOn_const
    (c := (1 : ℝ)-Real.exp (-Real.log n)) (convex_Ici (0 : ℝ)))
  convert hh using 1
  funext u
  change _ = min (1-Real.exp (-Real.log n*u)) (1-Real.exp (-Real.log n))
  unfold tailMass
  by_cases h : u ≤ 1
  · rw [min_eq_left h, min_eq_left]
    apply sub_le_sub_left _ _
    apply Real.exp_le_exp.mpr
    simpa using mul_le_mul_of_nonpos_left h (neg_nonpos.mpr (log_card_pos hn).le)
  · have h' := le_of_not_ge h
    rw [min_eq_right h', min_eq_right]
    · simp
    apply sub_le_sub_left _ _
    apply Real.exp_le_exp.mpr
    simpa using mul_le_mul_of_nonpos_left h' (neg_nonpos.mpr (log_card_pos hn).le)

theorem omegaBound_concave {n : ℕ} (hn : 2 ≤ n) :
    ConcaveOn ℝ (Ici 0) (omegaBound n) := by
  let A := (tailMass n) '' Ici (0 : ℝ)
  have hA : A ⊆ Icc 0 (1-1/(n : ℝ)) := by
    rintro _ ⟨u,hu,rfl⟩
    exact tailMass_range hn hu
  have hq : ConcaveOn ℝ A (Real.qaryEntropy n) := by
    -- A concave increasing curve composed with the capped tail transform.
    refine ⟨?_, ?_⟩
    · change Convex ℝ ((tailMass n) '' Ici (0 : ℝ))
      have hc : Continuous (tailMass n) := by unfold tailMass; fun_prop
      exact ((convex_Ici (0 : ℝ)).isPreconnected.image _ hc.continuousOn).convex
    · exact fun x hx y hy a b ha hb hab =>
        (Real.strictConcaveOn_qaryEntropy (q := n)).concaveOn.2
          (⟨(hA hx).1,(hA hx).2.trans (sub_le_self _ (by positivity))⟩ : x ∈ Icc 0 1)
          (⟨(hA hy).1,(hA hy).2.trans (sub_le_self _ (by positivity))⟩ : y ∈ Icc 0 1) ha hb hab
  have hc := hq.comp (tailMass_concave hn)
    (fun x hx y hy hxy => (Real.qaryEntropy_strictMonoOn (q := n) hn).monotoneOn (hA hx) (hA hy) hxy)
  convert hc.smul (inv_nonneg.mpr (log_card_pos hn).le) using 1
  funext u
  simp [omegaBound,div_eq_mul_inv,mul_comm]

theorem omegaBound_continuous (n : ℕ) : Continuous (omegaBound n) :=
  (Real.qaryEntropy_continuous.comp (by unfold tailMass; fun_prop)).div_const _

@[simp] theorem omegaBound_zero (n : ℕ) : omegaBound n 0 = 0 := by
  simp [omegaBound,tailMass]

theorem omegaBound_one {n : ℕ} (hn : 2 ≤ n) : omegaBound n 1 = 1 := by
  have h₀ : 0 < (n : ℝ) := by positivity
  have h₁ : 0 < (n : ℝ)-1 := by exact sub_pos.mpr (by exact_mod_cast (show 1 < n by omega))
  have hex : Real.exp (-Real.log (n : ℝ)) = 1/(n : ℝ) := by
    rw [Real.exp_neg, Real.exp_log h₀, one_div]
  have hq : 0 ≤ 1-1/(n : ℝ) := by
    rw [sub_nonneg, div_le_iff₀ h₀, one_mul]
    linarith
  have hscaled := negMulLog_scaled hq h₁
  have hratio : (1-1/(n : ℝ))/((n : ℝ)-1)=1/(n : ℝ) := by field_simp
  rw [hratio] at hscaled
  unfold omegaBound tailMass
  rw [min_self, mul_one, hex]
  unfold Real.qaryEntropy
  rw [Int.cast_sub, Int.cast_natCast, Int.cast_one,Real.binEntropy_eq_negMulLog_add_negMulLog_one_sub]
  have hh : 1-(1-1/(n : ℝ)) = 1/(n : ℝ) := by ring
  rw [hh]
  apply (div_eq_iff (log_card_pos hn).ne').mpr
  have he : (n : ℝ)*Real.negMulLog (1/(n : ℝ)) = Real.log n := by
    rw [Real.negMulLog, Real.log_div one_ne_zero h₀.ne', Real.log_one]
    field_simp
    ring
  linarith

/-- Finite-loss pointwise version of Proposition 2.7. -/
theorem entropy_le_omega {n : ℕ} (hn : 2 ≤ n) (p : Law n) (t : Fin n)
    (hp : 0 < p.prob t) : entropy p ≤ omegaBound n (logLoss p t) := by
  by_cases h : logLoss p t ≤ 1
  · have hd : -Real.log (n : ℝ)*logLoss p t = Real.log (p.prob t) := by
      unfold logLoss
      field_simp [(log_card_pos hn).ne']
    simpa [omegaBound,tailMass,min_eq_left h, hd, Real.exp_log hp] using entropy_le_qary hn p t
  · have he : tailMass n (logLoss p t) = tailMass n 1 := by
      unfold tailMass
      rw [min_eq_right (le_of_not_ge h), min_self]
    change entropy p ≤ Real.qaryEntropy n (tailMass n (logLoss p t)) / Real.log n
    rw [he]
    change entropy p ≤ omegaBound n 1
    rw [omegaBound_one hn]
    exact entropy_le_one hn p

/-- Exact quantitative Jensen bound on the normalized data probability space,
given the pointwise bound including the chosen outside-domain convention. -/
theorem quantitative_bound_probability {X : Type*} [MeasurableSpace X] (μ : Measure X)
    [IsProbabilityMeasure μ] {n : ℕ} (hn : 2 ≤ n) (e h : X → ℝ)
    (he : Integrable e μ) (hh : Integrable h μ)
    (hom : Integrable (omegaBound n ∘ e) μ) (he₀ : ∀ᵐ x ∂μ, 0 ≤ e x)
    (hle : ∀ᵐ x ∂μ, h x ≤ omegaBound n (e x)) :
    (∫ x, h x ∂μ) ≤ omegaBound n (∫ x, e x ∂μ) :=
  (integral_mono_ae hh hom hle).trans
    ((omegaBound_concave hn).le_map_integral (omegaBound_continuous n).continuousOn
      isClosed_Ici he₀ he hom)

theorem entropy_vanishes_from_quantitative_bound {n : ℕ} {E H : ℕ → ℝ}
    (hE : Tendsto E atTop (𝓝 0)) (hH : ∀ k, 0 ≤ H k ∧ H k ≤ omegaBound n (E k)) :
    Tendsto H atTop (𝓝 0) := by
  have h := (omegaBound_continuous n).continuousAt.tendsto.comp hE
  rw [omegaBound_zero] at h
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h
    (fun k => (hH k).1) (fun k => (hH k).2)

end LearningDynamics

namespace LearningDynamics

theorem omegaBound_monotoneOn {n : ℕ} (hn : 2 ≤ n) : MonotoneOn (omegaBound n) (Ici 0) := by
  intro a ha b hb hab
  apply div_le_div_of_nonneg_right _ (log_card_pos hn).le
  apply (Real.qaryEntropy_strictMonoOn (q := n) hn).monotoneOn
    (tailMass_range hn ha) (tailMass_range hn hb)
  apply sub_le_sub_left
  apply Real.exp_le_exp.mpr
  exact mul_le_mul_of_nonpos_left (min_le_min_right _ hab) (neg_nonpos.mpr (log_card_pos hn).le)

/-- Proposition 2.7's finite-measure factor, after checking the pointwise bound. -/
theorem quantitative_bound_measure {X : Type*} [MeasurableSpace X] (μ : Measure X)
    [IsFiniteMeasure μ] [NeZero μ] {n : ℕ} (hn : 2 ≤ n) (e h : X → ℝ)
    (he : Integrable e μ) (hh : Integrable h μ)
    (hom : Integrable (omegaBound n ∘ e) μ) (he₀ : ∀ᵐ x ∂μ, 0 ≤ e x)
    (hle : ∀ᵐ x ∂μ, h x ≤ omegaBound n (e x)) :
    (∫ x, h x ∂μ) ≤ μ.real Set.univ * omegaBound n ((∫ x, e x ∂μ)/μ.real Set.univ) := by
  have hM₀ : μ Set.univ ≠ 0 := by
    intro hz
    exact NeZero.ne μ (Measure.measure_univ_eq_zero.mp hz)
  have hM : 0 < μ.real Set.univ :=
    ENNReal.toReal_pos hM₀ (measure_ne_top μ Set.univ)
  have hJ := (omegaBound_concave hn).le_map_average (omegaBound_continuous n).continuousOn
    isClosed_Ici he₀ he hom
  rw [MeasureTheory.average_eq, MeasureTheory.average_eq] at hJ
  simp only [smul_eq_mul, ← div_eq_inv_mul] at hJ
  exact (integral_mono_ae hh hom hle).trans ((div_le_iff₀ hM).mp hJ |>.trans_eq (mul_comm _ _))

theorem quantitative_model_bound {X : Type*} [MeasurableSpace X] (μ : Measure X)
    [IsFiniteMeasure μ] [NeZero μ] {n : ℕ} (hn : 2 ≤ n)
    (S : Set X) (p : X → Law n) (truth : X → Fin n)
    (hpos : ∀ x ∈ S, 0 < (p x).prob (truth x))
    (he : Integrable (withUncovered S (fun x => logLoss (p x) (truth x))) μ)
    (hh : Integrable (withUncovered S (fun x => entropy (p x))) μ)
    (hom : Integrable (omegaBound n ∘ withUncovered S (fun x => logLoss (p x) (truth x))) μ) :
    (∫ x, withUncovered S (fun x => entropy (p x)) x ∂μ) ≤
      μ.real Set.univ * omegaBound n
        ((∫ x, withUncovered S (fun x => logLoss (p x) (truth x)) x ∂μ)/μ.real Set.univ) := by
  apply quantitative_bound_measure μ hn _ _ he hh hom
  · exact Filter.Eventually.of_forall (fun x => by
      unfold withUncovered
      split <;> first | exact logLoss_nonneg hn (p x) (truth x) | norm_num)
  · exact Filter.Eventually.of_forall (fun x => by
      by_cases hx : x ∈ S
      · simpa [withUncovered,hx] using entropy_le_omega hn (p x) (truth x) (hpos x hx)
      · simp [withUncovered,hx,omegaBound_one hn])

/-- Entropy controls the confidence of any selected maximizer. -/
theorem entropy_ge_logLoss_of_max {n : ℕ} (hn : 2 ≤ n) (p : Law n) (t : Fin n)
    (ht : ∀ i, p.prob i ≤ p.prob t) :
    logLoss p t ≤ entropy p := by
  have ht₀ : 0 < p.prob t := by
    by_contra h
    have hzero (i : Fin n) : p.prob i = 0 :=
      le_antisymm ((ht i).trans (le_of_not_gt h)) (p.nonneg i)
    simpa [hzero] using p.total
  unfold logLoss entropy entropyRaw
  apply div_le_div_of_nonneg_right _ (log_card_pos hn).le
  calc
    _ = ∑ i, p.prob i * (-Real.log (p.prob t)) := by rw [← Finset.sum_mul,p.total,one_mul]
    _ ≤ _ := Finset.sum_le_sum fun i _ => by
      by_cases h : p.prob i = 0
      · simp [h]
      · rw [Real.negMulLog, neg_mul, ← mul_neg]
        exact mul_le_mul_of_nonneg_left
          (neg_le_neg (Real.log_le_log (lt_of_le_of_ne (p.nonneg i) (Ne.symm h)) (ht i))) (p.nonneg i)

def confidenceRate (n : ℕ) (h : ℝ) : ℝ := Real.exp (-Real.log n*h)

theorem probability_ge_confidenceRate {n : ℕ} (hn : 2 ≤ n) (p : Law n) (t : Fin n)
    (ht : ∀ i, p.prob i ≤ p.prob t) :
    confidenceRate n (entropy p) ≤ p.prob t := by
  have h := entropy_ge_logLoss_of_max hn p t ht
  have h' := (div_le_iff₀ (log_card_pos hn)).mp h
  have hp : 0 < p.prob t := by
    by_contra h₀
    have hz (i : Fin n) : p.prob i = 0 :=
      le_antisymm ((ht i).trans (le_of_not_gt h₀)) (p.nonneg i)
    simpa [hz] using p.total
  rw [← Real.exp_log hp]
  exact Real.exp_le_exp.mpr (by nlinarith)

/-- Jensen step of Proposition 2.9 once calibration has identified population
accuracy with average confidence on the chosen core. -/
theorem calibrated_jensen_bound {X : Type*} [MeasurableSpace X] (μ : Measure X)
    [IsProbabilityMeasure μ] {n : ℕ} (hn : 2 ≤ n)
    (p : X → Law n) (pick : X → Fin n) (hmax : ∀ x i, (p x).prob i ≤ (p x).prob (pick x))
    (he : Integrable (fun x => entropy (p x)) μ)
    (hc : Integrable (fun x => (p x).prob (pick x)) μ)
    (hf : Integrable (fun x => confidenceRate n (entropy (p x))) μ)
    (acc : ℝ) (hcal : acc = ∫ x, (p x).prob (pick x) ∂μ) :
    confidenceRate n (∫ x, entropy (p x) ∂μ) ≤ acc := by
  have hcv : ConvexOn ℝ Set.univ (confidenceRate n) := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    have h := convexOn_exp.2 (Set.mem_univ (-Real.log n*x)) (Set.mem_univ (-Real.log n*y)) ha hb hab
    simp only [confidenceRate, smul_eq_mul] at h ⊢
    convert h using 2
    ring
  rw [hcal]
  exact (hcv.map_integral_le (by unfold confidenceRate; fun_prop) isClosed_univ
    (Filter.Eventually.of_forall (fun _ => Set.mem_univ _)) he hf).trans
      (integral_mono_ae hf hc (Filter.Eventually.of_forall fun x =>
        probability_ge_confidenceRate hn (p x) (pick x) (hmax x)))

end LearningDynamics

namespace LearningDynamics

def jsCore {X : Type*} (score : X → ℝ) (τ : ℝ) : Set X := {x | score x ≤ τ}

def coverage {X : Type*} [MeasurableSpace X] (μ : Measure X) (S : Set X) : ℝ := μ.real S

def empiricalMass {X : Type*} (D : Set X) {N : ℕ} (samples : Fin N → X) : ℝ :=
  ((Finset.univ.filter (fun i => samples i ∈ D)).card : ℝ) / N

def coreAccuracy (covered errors : ℝ) : ℝ := 1 - errors/covered

/-- Equation (9) on the event on which coverage and error-mass estimates hold. -/
theorem empirical_lower_bound {c r ch rh ε : ℝ}
    (hr : 0 ≤ r) (hc : ε < ch)
    (hcov : |c-ch| ≤ ε) (herr : |r-rh| ≤ ε) :
    coreAccuracy (ch-ε) (rh+ε) ≤ coreAccuracy c r := by
  have hlow : ch-ε ≤ c := by linarith [(abs_le.mp hcov).1]
  have hh : 0 < ch-ε := sub_pos.mpr hc
  have hc₀ := hh.trans_le hlow
  have hhigh : r ≤ rh+ε := by linarith [(abs_le.mp herr).2]
  unfold coreAccuracy
  apply sub_le_sub_left _ _
  exact (div_le_div_of_nonneg_left hr hh hlow).trans (div_le_div_of_nonneg_right hhigh hh.le)

/-- Equation (10) on the same deterministic simultaneous event. -/
theorem empirical_uniform_error {c r ch rh ε κ : ℝ}
    (hr : 0 ≤ r) (hrc : r ≤ c) (hk : ε < κ) (hh : κ ≤ ch)
    (hcov : |c-ch| ≤ ε) (herr : |r-rh| ≤ ε) :
    |coreAccuracy c r-coreAccuracy ch rh| ≤ (2*ε)/κ := by
  have hε : 0 ≤ ε := (abs_nonneg _).trans hcov
  have hk₀ : 0 < κ := hε.trans_lt hk
  have hc : 0 < c := by linarith [(abs_le.mp hcov).1]
  have hch : 0 < ch := hk₀.trans_le hh
  have hfrac : 0 ≤ r/c := div_nonneg hr hc.le
  have hfrac₁ : r/c ≤ 1 := (div_le_iff₀ hc).mpr (by simpa using hrc)
  have heq : coreAccuracy c r-coreAccuracy ch rh =
      -((r-rh)+(r/c)*(ch-c))/ch := by
    unfold coreAccuracy
    field_simp [hc.ne',hch.ne']
    ring
  rw [heq, abs_div, abs_neg, abs_of_nonneg hch.le]
  have hb : |(r/c)*(ch-c)| ≤ ε := by
    rw [abs_mul,abs_of_nonneg hfrac,abs_sub_comm]
    exact (mul_le_of_le_one_left (abs_nonneg _) hfrac₁).trans hcov
  have hnum : |(r-rh)+(r/c)*(ch-c)| ≤ 2*ε :=
    (abs_add_le _ _).trans (by linarith)
  exact (div_le_div_of_nonneg_right hnum hch.le).trans
    (div_le_div_of_nonneg_left (by positivity) hk₀ hh)

theorem empirical_bounds_simultaneously {T : Type*} (c r ch rh : T → ℝ)
    {ε κ : ℝ} (hk : ε < κ) (hr : ∀ t, 0 ≤ r t ∧ r t ≤ c t)
    (hcov : ∀ t, |c t-ch t| ≤ ε) (herr : ∀ t, |r t-rh t| ≤ ε) :
    (∀ t, ε < ch t → coreAccuracy (ch t-ε) (rh t+ε) ≤ coreAccuracy (c t) (r t)) ∧
    (∀ t, κ ≤ ch t → |coreAccuracy (c t) (r t)-coreAccuracy (ch t) (rh t)| ≤ (2*ε)/κ) :=
  ⟨fun t ht => empirical_lower_bound (hr t).1 ht (hcov t) (herr t),
    fun t ht => empirical_uniform_error (hr t).1 (hr t).2 hk ht (hcov t) (herr t)⟩

def correct {n : ℕ} (pred trueLabel : Fin n) : ℝ := if pred = trueLabel then 1 else 0

/-- Pointwise step of Proposition 3.16. -/
theorem majority_correct_lower {n : ℕ} (p : Law n) (pick t : Fin n)
    (hmax : ∀ i, p.prob i ≤ p.prob pick) : 2*p.prob t-1 ≤ correct pick t := by
  by_cases h : pick = t
  · simp [correct,h]; linarith [p.le_one t]
  · have hh : p.prob t + p.prob pick ≤ 1 := by
      have ht : t ∈ (Finset.univ : Finset (Fin n)).erase pick :=
        Finset.mem_erase.mpr ⟨Ne.symm h,Finset.mem_univ _⟩
      have hle := Finset.single_le_sum
        (s := (Finset.univ : Finset (Fin n)).erase pick) (fun i _ => p.nonneg i) ht
      have hsum := Finset.sum_erase_add Finset.univ p.prob (Finset.mem_univ pick)
      rw [p.total] at hsum
      linarith
    simp [correct,h]
    linarith [hmax t]

theorem collision_ge_confidence {n : ℕ} (hn : 2 ≤ n) (p : Law n) :
    confidenceRate n (entropy p) ≤ ∑ i, p.prob i * p.prob i := by
  let A := (Finset.univ : Finset (Fin n)).filter (fun i => 0 < p.prob i)
  have hA : ∑ i ∈ A, p.prob i = 1 := by
    rw [← p.total, Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro i _
    by_cases h : 0 < p.prob i
    · simp [h]
    · have h' := le_antisymm (le_of_not_gt h) (p.nonneg i)
      simp [h'];
  have hsum (f : ℝ → ℝ) :
      (∑ i ∈ A, p.prob i * f (p.prob i)) = ∑ i, p.prob i * f (p.prob i) := by
    unfold A
    rw [Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro i _
    by_cases h : 0 < p.prob i
    · simp [h]
    · have h' := le_antisymm (le_of_not_gt h) (p.nonneg i)
      simp [h']
  have h := strictConcaveOn_log_Ioi.concaveOn.le_map_sum (t := A) (w := p.prob) (p := p.prob)
    (fun i _ => p.nonneg i) hA (fun i hi => (Finset.mem_filter.mp hi).2)
  simp only [smul_eq_mul, hsum] at h
  have hsum' := hsum id
  change (∑ i ∈ A, p.prob i * p.prob i) = _ at hsum'
  rw [hsum'] at h
  have hval : -Real.log (n : ℝ)*entropy p = ∑ i, p.prob i * Real.log (p.prob i) := by
    unfold entropy entropyRaw
    simp_rw [Real.negMulLog,neg_mul,Finset.sum_neg_distrib]
    field_simp [(log_card_pos hn).ne']
  have hpos : 0 < ∑ i, p.prob i*p.prob i := by
    by_contra! hh
    have hz (i : Fin n) : p.prob i = 0 := by
      have hi := Finset.single_le_sum
        (s := (Finset.univ : Finset (Fin n))) (f := fun i => p.prob i*p.prob i)
        (fun j _ => mul_nonneg (p.nonneg j) (p.nonneg j)) (Finset.mem_univ i)
      nlinarith [hi.trans hh]
    simpa [hz] using p.total
  unfold confidenceRate
  rw [hval, ← Real.exp_log hpos]
  exact Real.exp_le_exp.mpr h

theorem calibrated_ensemble_linear_bound {n : ℕ} {h acc : ℝ}
    (hm : 2*confidenceRate n h-1 ≤ acc) : 1-2*Real.log n*h ≤ acc := by
  have h' := Real.add_one_le_exp (-Real.log n*h)
  unfold confidenceRate at hm
  linarith

end LearningDynamics

namespace LearningDynamics

def entropyCore {X : Type*} (meanEntropy sumEntropy : X → ℝ) (τ : ℝ) : Set X :=
  {x | max (meanEntropy x) (sumEntropy x) < τ}

def entropyCoreExt {X : Type*} (meanEntropy sumEntropy : X → ℝ≥0∞) (τ : ℝ≥0∞) : Set X :=
  {x | max (meanEntropy x) (sumEntropy x) < τ}

theorem entropyCore_antitone_threshold {X : Type*} (h s : X → ℝ) :
    Monotone (entropyCore h s) :=
  fun _ _ hab _ hx => lt_of_lt_of_le hx hab

/-- First measure bound in Theorem 3.14, written without undefined division. -/
theorem entropyCore_markov {X : Type*} [MeasurableSpace X] (μ : Measure X)
    (h s : X → ℝ≥0∞) (τ : ℝ≥0∞) (hh : Measurable h) (hs : Measurable s)
    (j : X → ℝ≥0∞) (hj : Measurable j) (hjh : ∀ x, h x ≤ j x + s x) :
    τ * μ (entropyCoreExt h s τ)ᶜ ≤ (∫⁻ x, j x ∂μ) + (∫⁻ x, s x ∂μ) := by
  have hmax : Measurable (fun x => max (h x) (s x)) := hh.max hs
  have he : (entropyCoreExt h s τ)ᶜ = {x | τ ≤ max (h x) (s x)} := by
    ext x
    change (¬ max (h x) (s x) < τ) ↔ τ ≤ max (h x) (s x)
    exact not_lt
  rw [he]
  calc
    _ ≤ ∫⁻ x, max (h x) (s x) ∂μ := mul_meas_ge_le_lintegral hmax τ
    _ ≤ ∫⁻ x, j x+s x ∂μ := lintegral_mono fun x => max_le (hjh x) (le_add_self)
    _ = _ := lintegral_add_left hj _

theorem entropyCore_loss_markov {X : Type*} [MeasurableSpace X] (μ : Measure X)
    (h s e : X → ℝ≥0∞) (τ δ : ℝ≥0∞) (he : Measurable e)
    (hsmall : ∀ x, e x < δ → max (h x) (s x) < τ) :
    δ * μ (entropyCoreExt h s τ)ᶜ ≤ ∫⁻ x, e x ∂μ := by
  calc
    _ ≤ δ * μ {x | δ ≤ e x} := by
      gcongr
      intro x hx
      exact le_of_not_gt (fun ht => hx (hsmall x ht))
    _ ≤ _ := mul_meas_ge_le_lintegral he δ

private theorem negMulLog_pos_of_prob {q : ℝ} (h₀ : 0 < q) (h₁ : q < 1) :
    0 < Real.negMulLog q := by
  rw [Real.negMulLog, neg_mul, ← mul_neg]
  exact mul_pos h₀ (neg_pos.mpr (Real.log_neg h₀ h₁))

private theorem exists_positive_coordinate {n : ℕ} (p : Law n) : ∃ i, 0 < p.prob i := by
  by_contra! h
  have hz (i : Fin n) : p.prob i = 0 := le_antisymm (h i) (p.nonneg i)
  simpa [hz] using p.total

@[simp] theorem entropy_point {n : ℕ} (i : Fin n) : entropy (.point i) = 0 := by
  unfold entropy entropyRaw Law.point
  change (∑ j, Real.negMulLog (atom i j))/Real.log n = 0
  simp [atom, apply_ite]

theorem entropy_zero_iff_point {n : ℕ} (hn : 2 ≤ n) (p : Law n) :
    entropy p = 0 ↔ ∃ i, p = .point i := by
  constructor
  · intro hp
    have hsum : entropyRaw p.prob = 0 := (div_eq_zero_iff.mp hp).resolve_right (log_card_pos hn).ne'
    have hterm (i : Fin n) : Real.negMulLog (p.prob i) = 0 := by
      have hi := Finset.single_le_sum (s := (Finset.univ : Finset (Fin n)))
        (f := fun j => Real.negMulLog (p.prob j))
        (fun j _ => Real.negMulLog_nonneg (p.nonneg j) (p.le_one j)) (Finset.mem_univ i)
      exact le_antisymm (by simpa [entropyRaw,hsum] using (hi.trans_eq hsum))
        (Real.negMulLog_nonneg (p.nonneg i) (p.le_one i))
    obtain ⟨t,ht⟩ := exists_positive_coordinate p
    have ht₁ : p.prob t = 1 := le_antisymm (p.le_one t)
      (le_of_not_gt fun h => (negMulLog_pos_of_prob ht h).ne' (hterm t))
    refine ⟨t,Law.ext_prob (funext fun i => ?_)⟩
    by_cases h : i = t
    · subst i; simpa [Law.point,atom] using ht₁
    · have hi : i ∈ (Finset.univ : Finset (Fin n)).erase t := Finset.mem_erase.mpr ⟨h,Finset.mem_univ _⟩
      have hsum' := Finset.sum_erase_add Finset.univ p.prob (Finset.mem_univ t)
      rw [p.total,ht₁,add_eq_right] at hsum'
      have hzero : p.prob i = 0 := le_antisymm
        ((Finset.single_le_sum (fun j _ => p.nonneg j) hi).trans_eq hsum') (p.nonneg i)
      simp [Law.point,atom,h,hzero]
  · rintro ⟨i,rfl⟩; exact entropy_point i

theorem shared_atom_of_zero_pooled_entropy {m n : ℕ} (hm : 0 < m) (hn : 2 ≤ n)
    (p : Fin m → Law n) (h : entropy (average hm p) = 0) :
    ∃ t, ∀ i, p i = .point t := by
  obtain ⟨t,ht⟩ := (entropy_zero_iff_point hn (average hm p)).mp h
  refine ⟨t,fun i => Law.ext_prob (funext fun a => ?_)⟩
  have hoff (j : Fin m) (b : Fin n) (hb : b ≠ t) : (p j).prob b = 0 := by
    have hz : (average hm p).prob b = 0 := by rw [ht]; simp [Law.point,atom,hb]
    change (∑ i, (p i).prob b)/(m : ℝ) = 0 at hz
    have hsum := (div_eq_zero_iff.mp hz).resolve_right (by positivity)
    have hh := Finset.single_le_sum (s := (Finset.univ : Finset (Fin m)))
      (f := fun k => (p k).prob b) (fun k _ => (p k).nonneg b) (Finset.mem_univ j)
    exact le_antisymm (hh.trans_eq hsum) ((p j).nonneg b)
  by_cases h₀ : a = t
  · subst a
    have htotal := (p i).total
    rw [Finset.sum_eq_single t (fun j _ hj => hoff i j hj) (fun h => (h (Finset.mem_univ _)).elim)] at htotal
    simpa [Law.point,atom] using htotal
  · simp [Law.point,atom,h₀,hoff i a h₀]

/-- Pointwise algebra for Theorem 3.6, with shared full label space. -/
theorem zero_js_and_sum_entropy_shared {m n : ℕ} (hm : 0 < m) (hn : 2 ≤ n)
    (p : Fin m → Law n) (hjs : js hm p = 0) (hs : (∑ i, entropy (p i)) = 0) :
    ∃ t, ∀ i, p i = .point t := by
  unfold js averageValue at hjs
  rw [hs,zero_div,sub_zero] at hjs
  exact shared_atom_of_zero_pooled_entropy hm hn p hjs

end LearningDynamics

namespace LearningDynamics

/-- Local predictions recorded in a common label space. Each active chart
retains its native normalized entropy, separately from the common entropy. -/
structure Ensemble {X : Type*} [MeasurableSpace X] (C : ℕ) where
  count : ℕ
  domain : Fin count → Set X
  measurable_domain : ∀ i, MeasurableSet (domain i)
  predict : ∀ i, domain i → Law C
  nativeEntropy : ∀ i, domain i → ℝ
  nativeLoss : ∀ i, domain i → ℝ≥0∞

def Ensemble.knowledgeDomain {X : Type*} [MeasurableSpace X] {C : ℕ} (U : Ensemble (X := X) C) :
    Set X := ⋃ i, U.domain i

def Ensemble.active {X : Type*} [MeasurableSpace X] {C : ℕ} (U : Ensemble (X := X) C)
    (x : X) : Finset (Fin U.count) := Finset.univ.filter (fun i => x ∈ U.domain i)

theorem Ensemble.mem_active {X : Type*} [MeasurableSpace X] {C : ℕ} (U : Ensemble (X := X) C)
    {x : X} {i : Fin U.count} :
    i ∈ U.active x ↔ x ∈ U.domain i := by simp [active]

def Ensemble.activeModels {X : Type*} [MeasurableSpace X] {C : ℕ} (U : Ensemble (X := X) C) :
    Finset (Fin U.count) := Finset.univ.filter (fun i => (U.domain i).Nonempty)

theorem Ensemble.active_card_le {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) (x : X) : (U.active x).card ≤ U.activeModels.card := by
  apply Finset.card_le_card
  intro i hi
  simp only [activeModels, Finset.mem_filter, Finset.mem_univ, true_and]
  exact ⟨x,(U.mem_active).mp hi⟩

def Ensemble.localPredict {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) {x : X} :
    (i : ↥(U.active x)) → Law C := fun i => U.predict i.val ⟨x,U.mem_active.mp i.property⟩

def Ensemble.localTable {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) (x : X) : Fin (U.active x).card → Law C :=
  fun i => U.localPredict ((Fintype.equivFinOfCardEq (Fintype.card_coe (U.active x))).symm i)

def Ensemble.localJS {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) (x : X) : ℝ :=
  if h : 0 < (U.active x).card then js h (U.localTable x) else 0

def Ensemble.localMeanEntropy {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) (x : X) : ℝ :=
  if h : 0 < (U.active x).card then entropy (average h (U.localTable x)) else 1

def Ensemble.localSumEntropy {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) (x : X) : ℝ :=
  if 0 < (U.active x).card then
    ∑ i : ↥(U.active x), U.nativeEntropy i.val ⟨x,U.mem_active.mp i.property⟩
  else 1

def Ensemble.localSumLoss {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) (x : X) : ℝ≥0∞ :=
  if 0 < (U.active x).card then
    ∑ i : ↥(U.active x), U.nativeLoss i.val ⟨x,U.mem_active.mp i.property⟩
  else 1

def Ensemble.core {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) (τ : ℝ) : Set X :=
  entropyCore U.localMeanEntropy U.localSumEntropy τ

theorem Ensemble.core_covered {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) {τ : ℝ} (hτ : τ < 1) :
    U.core τ ⊆ U.knowledgeDomain := by
  intro x hx
  by_contra h
  have ha : ¬ 0 < (U.active x).card := by
    intro hp
    obtain ⟨i,hi⟩ := Finset.card_pos.mp hp
    exact h (mem_iUnion.mpr ⟨i,U.mem_active.mp hi⟩)
  have ha' : ¬ (U.active x).Nonempty := fun hne => ha (Finset.card_pos.mpr hne)
  have hh : (1 : ℝ) < τ := by
    simpa [Ensemble.core, entropyCore,localMeanEntropy,localSumEntropy,ha,ha'] using hx
  exact (not_lt_of_ge hτ.le) hh

structure EnsembleLearningProcess {X : Type*} [MeasurableSpace X] (C : ℕ) where
  state : ℕ → Ensemble (X := X) C
  identify : ∀ k, Fin (state k).count ↪ Fin (state (k+1)).count
  increasing : Monotone (fun k => (state k).knowledgeDomain)
  loss : ℕ → ℝ≥0∞
  decreasing : StrictAnti loss

def EnsembleLearningProcess.successful {X : Type*} [MeasurableSpace X] {C : ℕ}
    (P : EnsembleLearningProcess (X := X) C) : Prop := Tendsto P.loss atTop (𝓝 0)

structure EnvironmentFamily (X E : Type*) [MeasurableSpace X] where
  measure : E → Measure X
  probability : ∀ e, IsProbabilityMeasure (measure e)

structure Learner (X E A : Type*) where
  Knowledge : Type
  topology : TopologicalSpace Knowledge
  update : Knowledge → X → Knowledge
  policy : Knowledge → E → A

/-- Definition 4.1 on a realized sample path. Sampling laws are specified
separately, rather than assuming independent environments. -/
structure LifelongPath {X E A : Type*} (model : Learner X E A)
    (evaluate : A → E → ℝ) (memory : A → ℝ) (ε : ℝ) where
  env : ℕ → E
  sample : ℕ → X
  state : ℕ → model.Knowledge
  recurrence : ∀ k, state (k+1) = model.update (state k) (sample k)
  evaluate_retained : ∀ k,
    evaluate (model.policy (state k) (env (k+1))) (env (k+1)) - ε <
    evaluate (model.policy (state (k+1)) (env (k+1))) (env (k+1))
  memory_retained : ∀ k,
    memory (model.policy (state k) (env (k+1))) - ε <
    memory (model.policy (state (k+1)) (env (k+1)))

structure LifelongEnsemblePath (X E A : Type)
    (evaluate : A → E → ℝ) (memory : ∀ n, (Fin n → A) → ℝ) (ε : ℝ) where
  env : ℕ → E
  sample : ℕ → X
  count : ℕ → ℕ
  learner : ∀ k, Fin (count k) → Learner X E A
  state : ∀ k i, (learner k i).Knowledge
  retained : ∀ k, Fin (count k) ↪ Fin (count (k+1))
  persist : ∀ k i, learner (k+1) (retained k i) = learner k i
  update_retained : ∀ k i, state (k+1) (retained k i) =
    (persist k i).symm ▸ (learner k i).update (state k i) (sample k)
  aggregate : ∀ k, (Fin (count k) → A) → A
  evaluate_retained : ∀ k,
    evaluate (aggregate k (fun i => (learner k i).policy (state k i) (env (k+1)))) (env (k+1)) - ε <
    evaluate (aggregate (k+1) (fun i =>
      (learner (k+1) i).policy (state (k+1) i) (env (k+1)))) (env (k+1))
  memory_retained : ∀ k,
    memory (count k) (fun i => (learner k i).policy (state k i) (env (k+1))) - ε <
    memory (count (k+1)) (fun i => (learner (k+1) i).policy (state (k+1) i) (env (k+1)))

end LearningDynamics

namespace LearningDynamics

def ensembleLoss {m n : ℕ} (p : Fin m → Law n) (t : Fin n) : ℝ :=
  ∑ i, logLoss (p i) t

theorem logLoss_antitoneAt {n : ℕ} (hn : 2 ≤ n) (p q : Law n) (t : Fin n)
    (hpos : 0 < q.prob t) (h : q.prob t ≤ p.prob t) :
    logLoss p t ≤ logLoss q t :=
  div_le_div_of_nonneg_right (neg_le_neg (Real.log_le_log hpos h)) (log_card_pos hn).le

private theorem ensembleLoss_nonneg {m n : ℕ} (hn : 2 ≤ n)
    (p : Fin m → Law n) (t : Fin n) : 0 ≤ ensembleLoss p t :=
  Finset.sum_nonneg fun i _ => logLoss_nonneg hn (p i) t

theorem sumEntropy_le_omega_sumLoss {m n : ℕ} (hn : 2 ≤ n) (p : Fin m → Law n)
    (t : Fin n) (hp : ∀ i, 0 < (p i).prob t) :
    (∑ i, entropy (p i)) ≤ m * omegaBound n (ensembleLoss p t) := by
  calc
    _ ≤ ∑ _i : Fin m, omegaBound n (ensembleLoss p t) := by
      apply Finset.sum_le_sum
      intro i _
      apply (entropy_le_omega hn (p i) t (hp i)).trans
      exact omegaBound_monotoneOn hn (logLoss_nonneg hn (p i) t) (ensembleLoss_nonneg hn p t)
        (Finset.single_le_sum (fun j _ => logLoss_nonneg hn (p j) t) (Finset.mem_univ i))
    _ = _ := by simp

/-- Common-label version of the local upper bound on pooled entropy. -/
theorem pooledEntropy_le_omega_sumLoss {m n : ℕ} (hm : 0 < m) (hn : 2 ≤ n)
    (p : Fin m → Law n) (t : Fin n) (hp : ∀ i, 0 < (p i).prob t) :
    entropy (average hm p) ≤ omegaBound n (ensembleLoss p t) := by
  have hm₀ : 0 < (m : ℝ) := by exact_mod_cast hm
  let δ := Real.exp (-Real.log n*ensembleLoss p t)
  have hδ : 0 < δ := Real.exp_pos _
  have hprob (i : Fin m) : δ ≤ (p i).prob t := by
    dsimp [δ]
    rw [← Real.exp_log (hp i)]
    apply Real.exp_le_exp.mpr
    have hi : logLoss (p i) t ≤ ensembleLoss p t :=
      Finset.single_le_sum (fun j _ => logLoss_nonneg hn (p j) t) (Finset.mem_univ i)
    have h := (div_le_iff₀ (log_card_pos hn)).mp hi
    unfold logLoss at h
    linarith
  have hav : δ ≤ (average hm p).prob t := by
    change δ ≤ (∑ i, (p i).prob t) / m
    apply (le_div_iff₀ hm₀).mpr
    calc
      _ = ∑ _i : Fin m, δ := by simp [mul_comm]
      _ ≤ _ := Finset.sum_le_sum fun i _ => hprob i
  have hv : logLoss (average hm p) t ≤ ensembleLoss p t := by
    unfold logLoss
    apply (div_le_iff₀ (log_card_pos hn)).mpr
    have h := Real.log_le_log hδ hav
    have he : Real.log δ = -Real.log n * ensembleLoss p t := Real.log_exp _
    rw [he] at h
    linarith
  apply (entropy_le_omega hn _ t (hδ.trans_le hav)).trans
  exact omegaBound_monotoneOn hn (logLoss_nonneg hn _ t) (ensembleLoss_nonneg hn p t) hv

theorem quantitative_core_local {m n : ℕ} (hm : 0 < m) (hn : 2 ≤ n)
    (p : Fin m → Law n) (t : Fin n) (hp : ∀ i, 0 < (p i).prob t) :
    max (entropy (average hm p)) (∑ i, entropy (p i)) ≤
      (m : ℝ) * omegaBound n (ensembleLoss p t) := by
  have h₁ := pooledEntropy_le_omega_sumLoss hm hn p t hp
  have h₂ := sumEntropy_le_omega_sumLoss hn p t hp
  have hm' : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hn₀ : 0 ≤ omegaBound n (ensembleLoss p t) := by
    rw [← omegaBound_zero n]
    exact omegaBound_monotoneOn hn (show (0 : ℝ) ∈ Ici 0 by simp) (ensembleLoss_nonneg hn p t) (ensembleLoss_nonneg hn p t)
  exact max_le (h₁.trans (le_mul_of_one_le_left hn₀ hm')) h₂

/-- Abstract convergence step for Theorem 3.12 with a uniform active-model
bound, once the local quantitative estimates have been integrated. -/
theorem ensemble_vanishes_from_envelopes {C : ℕ} (K : ℝ)
    {E H J : ℕ → ℝ} (hE : Tendsto E atTop (𝓝 0))
    (hH : ∀ k, 0 ≤ H k ∧ H k ≤ K*omegaBound C (E k))
    (hJ : ∀ k, 0 ≤ J k ∧ J k ≤ omegaBound C (E k)) :
    Tendsto H atTop (𝓝 0) ∧ Tendsto J atTop (𝓝 0) := by
  have ht := (omegaBound_continuous C).continuousAt.tendsto.comp hE
  rw [omegaBound_zero] at ht
  have hKt : Tendsto (fun k => K*omegaBound C (E k)) atTop (𝓝 0) := by
    simpa using (tendsto_const_nhds (x := K)).mul ht
  exact ⟨tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hKt
    (fun k => (hH k).1) (fun k => (hH k).2), entropy_vanishes_from_quantitative_bound hE hJ⟩

end LearningDynamics

namespace LearningDynamics

private theorem two_coordinates_le {n : ℕ} (p : Law n) {a b : Fin n} (hne : a ≠ b) :
    p.prob a + p.prob b ≤ 1 := by
  have hm : a ∈ (Finset.univ : Finset (Fin n)).erase b := Finset.mem_erase.mpr ⟨hne,Finset.mem_univ _⟩
  have hle := Finset.single_le_sum (s := (Finset.univ : Finset (Fin n)).erase b)
    (f := p.prob) (fun i _ => p.nonneg i) hm
  have hsum := Finset.sum_erase_add Finset.univ p.prob (Finset.mem_univ b)
  rw [p.total] at hsum
  linarith

private theorem prob_of_lowEntropy_gt {n : ℕ} (hn : 2 ≤ n) (p : Law n) (t : Fin n) {τ : ℝ}
    (hmax : ∀ i, p.prob i ≤ p.prob t) (he : entropy p < τ) :
    confidenceRate n τ < p.prob t := by
  have hv := probability_ge_confidenceRate hn p t hmax
  apply lt_of_lt_of_le _ hv
  unfold confidenceRate
  exact Real.exp_lt_exp.mpr (mul_lt_mul_of_neg_left he (neg_lt_zero.mpr (log_card_pos hn)))

/-- A separate sufficient threshold for Proposition 3.8's uniqueness and
agreement conclusion, in the common-label normalization. -/
theorem common_core_same_unique_label {m n : ℕ} (hm : 0 < m) (hn : 2 ≤ n)
    (p : Fin m → Law n) (t : Fin n) (pick : Fin m → Fin n) {τ : ℝ}
    (hmean : ∀ a, (average hm p).prob a ≤ (average hm p).prob t)
    (hmax : ∀ i a, (p i).prob a ≤ (p i).prob (pick i))
    (he : entropy (average hm p) < τ) (hei : ∀ i, entropy (p i) < τ)
    (hτ : 1-1/(2*(m : ℝ)) ≤ confidenceRate n τ) :
    (∀ i, pick i = t) ∧ (∀ i a, a ≠ t → (p i).prob a < (p i).prob t) := by
  have hm₀ : 0 < (m : ℝ) := by exact_mod_cast hm
  have hm₁ : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hh : (1/2 : ℝ) ≤ confidenceRate n τ := by
    apply le_trans _ hτ
    have h : 1/(2*(m : ℝ)) ≤ 1/2 :=
      div_le_div_of_nonneg_left zero_le_one (by norm_num) (by linarith)
    linarith
  have hmatch : ∀ i, pick i = t := by
    intro i
    by_contra hne
    have hi : (1/2 : ℝ) < (p i).prob (pick i) := hh.trans_lt (prob_of_lowEntropy_gt hn _ _ (hmax i) (hei i))
    have hb : 1/(2*(m : ℝ)) ≤ (average hm p).prob (pick i) := by
      rw [← div_div]
      exact div_le_div_of_nonneg_right
        (hi.le.trans (Finset.single_le_sum (fun j _ => (p j).nonneg (pick i)) (Finset.mem_univ i))) hm₀.le
    have hbar := hτ.trans_lt (prob_of_lowEntropy_gt hn _ _ hmean he)
    linarith [two_coordinates_le (average hm p) hne]
  refine ⟨hmatch,fun i a hne => ?_⟩
  have hi : (1/2 : ℝ) < (p i).prob t := by
    simpa [hmatch] using hh.trans_lt (prob_of_lowEntropy_gt hn _ _ (hmax i) (hei i))
  linarith [two_coordinates_le (p i) hne]

/-- Union-bound step in Proposition 3.19, separately from the two DKW tails. -/
theorem two_error_events {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    (badCoverage badError : Set Ω) {δ : ℝ≥0∞}
    (hc : P badCoverage ≤ δ/2) (he : P badError ≤ δ/2) :
    P (badCoverage ∪ badError) ≤ δ := by
  refine (measure_union_le _ _).trans ((add_le_add hc he).trans_eq ?_)
  rw [← ENNReal.add_div, ← two_mul, mul_comm (2 : ℝ≥0∞), ENNReal.mul_div_cancel_right]
  · exact two_ne_zero
  · exact ENNReal.ofNat_ne_top

/-- Definition 3.18's error-score reduction to a second scalar CDF. -/
def maskedScore {X : Type*} (j : X → ℝ) (error : Set X) (x : X) : ℝ :=
  if x ∈ error then j x else 2

theorem maskedScore_event {X : Type*} (j : X → ℝ) (error : Set X) {τ : ℝ}
    (hτ : τ < 2) : jsCore (maskedScore j error) τ = jsCore j τ ∩ error := by
  ext x
  by_cases h : x ∈ error <;> simp [jsCore,maskedScore,h,not_le_of_gt hτ]

end LearningDynamics

namespace LearningDynamics

/-- Integral test formulation of calibration: equality of the moments
against prediction-dependent tests that are measurable and bounded. -/
def CalibratedMoments {X : Type*} [MeasurableSpace X] {n : ℕ}
    (μ : Measure X) (p : X → Law n) (truth : X → Fin n) : Prop :=
  ∀ (a : Fin n) (g : Law n → ℝ),
    Measurable (fun x => g (p x)) → (∀ q, |g q| ≤ 1) →
    (∫ x, g (p x)*atom (truth x) a ∂μ) = ∫ x, g (p x)*(p x).prob a ∂μ

private theorem correct_eq_sum {n : ℕ} (a b : Fin n) :
    correct a b = ∑ j, atom a j * atom b j := by
  simp [correct,atom,eq_comm]

/-- Calibration on the selected probability space yields equality of
accuracy and expected confidence for any prediction-based tie rule. -/
theorem calibration_accuracy_identity {X : Type*} [MeasurableSpace X] {n : ℕ}
    (μ : Measure X) (p : X → Law n) (truth : X → Fin n) (pick : Law n → Fin n)
    (hcal : CalibratedMoments μ p truth)
    (hpick : ∀ a, Measurable (fun x => atom (pick (p x)) a))
    (hT : ∀ a, Integrable (fun x => atom (pick (p x)) a * atom (truth x) a) μ)
    (hP : ∀ a, Integrable (fun x => atom (pick (p x)) a * (p x).prob a) μ) :
    (∫ x, correct (pick (p x)) (truth x) ∂μ) = ∫ x, (p x).prob (pick (p x)) ∂μ := by
  simp_rw [correct_eq_sum]
  have hv (x : X) : (p x).prob (pick (p x)) = ∑ i, atom (pick (p x)) i * (p x).prob i := by
    simp [atom,ite_mul]
  simp_rw [hv]
  rw [integral_finset_sum _ (fun i _ => hT i),integral_finset_sum _ (fun i _ => hP i)]
  apply Finset.sum_congr rfl
  intro i _
  refine hcal i (fun q => atom (pick q) i) (hpick i) ?_
  intro q
  by_cases h : i = pick q <;> simp [atom,h]

/-- The tower-property identity for one constituent used in Proposition 3.16. -/
theorem calibration_collision_identity {X : Type*} [MeasurableSpace X] {n : ℕ}
    (μ : Measure X) (p : X → Law n) (truth : X → Fin n)
    (hcal : CalibratedMoments μ p truth) (hp : ∀ a, Measurable (fun x => (p x).prob a))
    (hT : ∀ a, Integrable (fun x => (p x).prob a * atom (truth x) a) μ)
    (hP : ∀ a, Integrable (fun x => (p x).prob a * (p x).prob a) μ) :
    (∫ x, (p x).prob (truth x) ∂μ) = ∫ x, ∑ a, (p x).prob a * (p x).prob a ∂μ := by
  have hv (x : X) : (p x).prob (truth x) = ∑ i, (p x).prob i * atom (truth x) i := by
    simp [atom,mul_ite]
  simp_rw [hv]
  rw [integral_finset_sum _ (fun i _ => hT i),integral_finset_sum _ (fun i _ => hP i)]
  exact Finset.sum_congr rfl (fun i _ => hcal i (fun q => q.prob i) (hp i)
    (fun q => by rw [abs_of_nonneg (q.nonneg i)]; exact q.le_one i))

theorem calibrated_core_accuracy {X : Type*} [MeasurableSpace X] (μ : Measure X)
    [IsProbabilityMeasure μ] {n : ℕ} (hn : 2 ≤ n)
    (p : X → Law n) (truth : X → Fin n) (pick : Law n → Fin n)
    (hmax : ∀ x i, (p x).prob i ≤ (p x).prob (pick (p x)))
    (hcal : CalibratedMoments μ p truth)
    (hpick : ∀ a, Measurable (fun x => atom (pick (p x)) a))
    (hT : ∀ a, Integrable (fun x => atom (pick (p x)) a * atom (truth x) a) μ)
    (hP : ∀ a, Integrable (fun x => atom (pick (p x)) a * (p x).prob a) μ)
    (he : Integrable (fun x => entropy (p x)) μ)
    (hc : Integrable (fun x => (p x).prob (pick (p x))) μ)
    (hf : Integrable (fun x => confidenceRate n (entropy (p x))) μ) :
    confidenceRate n (∫ x, entropy (p x) ∂μ) ≤ ∫ x, correct (pick (p x)) (truth x) ∂μ :=
  calibrated_jensen_bound μ hn p (fun x => pick (p x)) hmax he hc hf _
    (calibration_accuracy_identity μ p truth pick hcal hpick hT hP)

private theorem confidenceRate_convex (n : ℕ) : ConvexOn ℝ Set.univ (confidenceRate n) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  have h := convexOn_exp.2 (Set.mem_univ (-Real.log n*x)) (Set.mem_univ (-Real.log n*y)) ha hb hab
  simp only [confidenceRate, smul_eq_mul] at h ⊢
  convert h using 2
  ring

theorem ensemble_jensen_accuracy {X : Type*} [MeasurableSpace X] (μ : Measure X)
    [IsProbabilityMeasure μ] {m n : ℕ} (hm : 0 < m) (hn : 2 ≤ n)
    (p : X → Fin m → Law n) (truth predict : X → Fin n)
    (hmax : ∀ x a, (average hm (p x)).prob a ≤ (average hm (p x)).prob (predict x))
    (hE : ∀ i, Integrable (fun x => entropy (p x i)) μ)
    (hG : ∀ i, Integrable (fun x => confidenceRate n (entropy (p x i))) μ)
    (hK : ∀ i, Integrable (fun x => ∑ a, (p x i).prob a*(p x i).prob a) μ)
    (hTruth : ∀ i, Integrable (fun x => (p x i).prob (truth x)) μ)
    (hCorrect : Integrable (fun x => correct (predict x) (truth x)) μ)
    (hcal : ∀ i, (∫ x, (p x i).prob (truth x) ∂μ) =
      ∫ x, ∑ a, (p x i).prob a*(p x i).prob a ∂μ) :
    2*confidenceRate n ((∑ i, ∫ x, entropy (p x i) ∂μ)/(m : ℝ))-1 ≤
      ∫ x, correct (predict x) (truth x) ∂μ := by
  let e := fun i => ∫ x, entropy (p x i) ∂μ
  have hpos : 0 < (m : ℝ) := by exact_mod_cast hm
  have hsup := (confidenceRate_convex n).map_sum_le (t := (Finset.univ : Finset (Fin m)))
    (w := fun _ => (m : ℝ)⁻¹) (p := e) (fun _ _ => inv_nonneg.mpr hpos.le)
    (by simp [hpos.ne']) (fun _ _ => Set.mem_univ _)
  simp only [smul_eq_mul, ← div_eq_inv_mul, ← Finset.sum_div] at hsup
  have hj (i) : confidenceRate n (e i) ≤ ∫ x, (p x i).prob (truth x) ∂μ := by
    rw [hcal]
    apply ((confidenceRate_convex n).map_integral_le
      (by unfold confidenceRate; fun_prop) isClosed_univ (Filter.Eventually.of_forall (fun _ => Set.mem_univ _))
      (hE i) (hG i)).trans
    exact integral_mono_ae (hG i) (hK i) (Filter.Eventually.of_forall fun x =>
      collision_ge_confidence hn (p x i))
  have hsum : ∀ x, (average hm (p x)).prob (truth x) = (∑ i, (p x i).prob (truth x))/(m : ℝ) :=
    fun _ => rfl
  have hp : Integrable (fun x => (average hm (p x)).prob (truth x)) μ := by
    simp_rw [hsum]
    exact (integrable_finset_sum _ (fun i _ => hTruth i)).div_const _
  have hb : (∫ x, 2*(average hm (p x)).prob (truth x)-1 ∂μ) ≤
      ∫ x, correct (predict x) (truth x) ∂μ :=
    integral_mono_ae ((hp.const_mul 2).sub (integrable_const _)) hCorrect
      (Filter.Eventually.of_forall fun x => majority_correct_lower (average hm (p x)) _ _ (hmax x))
  rw [integral_sub (hp.const_mul 2) (integrable_const _), integral_const_mul, integral_const] at hb
  simp only [measureReal_univ_eq_one, one_smul] at hb
  have hmj : confidenceRate n ((∑ i, e i)/(m : ℝ)) ≤ ∫ x, (average hm (p x)).prob (truth x) ∂μ := by
    simp_rw [hsum]
    rw [integral_div,integral_finset_sum _ (fun i _ => hTruth i)]
    exact hsup.trans (div_le_div_of_nonneg_right (Finset.sum_le_sum (fun i _ => hj i)) hpos.le)
  linarith

end LearningDynamics

namespace LearningDynamics

/-- Proposition 3.9 with a variable number of active predictions on the
covered space. The restricted measure handles omitted points. -/
theorem ensemble_conservation_integral {X : Type*} [MeasurableSpace X] (μ : Measure X)
    (S : Set X) {n : ℕ} (m : X → ℕ) (hm : ∀ x, 0 < m x)
    (truth : X → Law n) (p : ∀ x, Fin (m x) → Law n)
    (h : ∀ᵐ x ∂μ.restrict S, ∀ i a, 0 < (p x i).prob a ∨ (truth x).prob a = 0)
    (hi : IntegrableOn (fun x => js (hm x) (p x)) S μ)
    (hj : IntegrableOn (fun x => rjsTruth (hm x) (truth x) (p x)) S μ) :
    -(∫ x in S, deriv (jsAlong (hm x) (truth x) (p x)) 0 ∂μ) =
      (∫ x in S, js (hm x) (p x) ∂μ) + ∫ x in S, rjsTruth (hm x) (truth x) (p x) ∂μ := by
  rw [integral_congr_ae (h.mono fun x hx => (js_conservation_derivative (hm x) (truth x) (p x) hx).deriv)]
  rw [integral_neg, neg_neg, integral_add hi hj]

/-- Any nonnegative null sequence has a non-increasing subsequence with
the same limit. The proof treats frequent zeros separately. -/
theorem nonnegative_null_subsequence (s : ℕ → ℝ) (h₀ : ∀ k, 0 ≤ s k)
    (hlim : Tendsto s atTop (𝓝 0)) :
    ∃ z : ℕ → ℕ, StrictMono z ∧ Antitone (s ∘ z) ∧ Tendsto (s ∘ z) atTop (𝓝 0) := by
  by_cases hz : ∀ k, ∃ j > k, s j = 0
  · let z : ℕ → ℕ := Nat.rec ((hz 0).choose) (fun _ k => (hz k).choose)
    have hm : StrictMono z := strictMono_nat_of_lt_succ (fun k => (hz (z k)).choose_spec.1)
    have hv : ∀ k, s (z k) = 0 := by
      intro k
      cases k with
      | zero => exact (hz 0).choose_spec.2
      | succ k => exact (hz (z k)).choose_spec.2
    refine ⟨z,hm,?_,hlim.comp hm.tendsto_atTop⟩
    intro a b _
    simp [Function.comp_apply,hv]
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
    have ha : Antitone (s ∘ z) := antitone_nat_of_succ_le (fun j =>
      (hnxt (z' j).val (z' j).property).choose_spec.2.le)
    exact ⟨z,hm,ha,hlim.comp hm.tendsto_atTop⟩

end LearningDynamics

namespace LearningDynamics

/-- The finite set of permitted output dimensions may vary from step to step
in Theorem 2.8. The zero-loss singleton convention is covered by adding
the identity envelope if singleton learners are present. -/
theorem vanishing_for_finite_envelopes {I : Type*} [Finite I] (g : I → ℝ → ℝ)
    (hg : ∀ i, Tendsto (g i) (𝓝 0) (𝓝 0))
    (E H : ℕ → ℝ) (hE : Tendsto E atTop (𝓝 0)) (hn : ∀ k, 0 ≤ H k)
    (hu : ∀ k, ∃ i, H k ≤ g i (E k)) :
    Tendsto H atTop (𝓝 0) := by
  rw [tendsto_order]
  constructor
  · intro a ha
    exact Filter.Eventually.of_forall fun k => ha.trans_le (hn k)
  · intro b hb
    have hi (i : I) : ∀ᶠ k in atTop, g i (E k) < b :=
      (tendsto_order.mp ((hg i).comp hE)).2 _ hb
    have hv : ∀ᶠ k in atTop, ∀ i, g i (E k) < b := Filter.eventually_all.mpr hi
    filter_upwards [hv] with k hk
    obtain ⟨i, hi'⟩ := hu k
    exact hi'.trans_lt (hk i)

/-- End to end from the finite-measure entropy envelopes to a decreasing
subprocess. The envelope family records the varying finite number of labels. -/
theorem model_law_of_learning {I : Type*} [Finite I] (g : I → ℝ → ℝ)
    (hg : ∀ i, Tendsto (g i) (𝓝 0) (𝓝 0))
    (E H : ℕ → ℝ) (hE : Tendsto E atTop (𝓝 0)) (hn : ∀ k, 0 ≤ H k)
    (hu : ∀ k, ∃ i, H k ≤ g i (E k)) :
    Tendsto H atTop (𝓝 0) ∧
      ∃ z : ℕ → ℕ, StrictMono z ∧ Antitone (H ∘ z) ∧ Tendsto (H ∘ z) atTop (𝓝 0) :=
  let hc := vanishing_for_finite_envelopes g hg E H hE hn hu
  ⟨hc,nonnegative_null_subsequence H hn hc⟩

#print axioms entropy_conservation_derivative
#print axioms model_conservation
#print axioms entropy_le_qary
#print axioms omegaBound_concave
#print axioms quantitative_model_bound
#print axioms model_law_of_learning
#print axioms calibrated_core_accuracy
#print axioms js_nonneg
#print axioms Ensemble.localJS
#print axioms zero_js_and_sum_entropy_shared
#print axioms common_core_same_unique_label
#print axioms js_conservation_derivative
#print axioms ensemble_conservation_integral
#print axioms ensemble_vanishes_from_envelopes
#print axioms entropyCore_markov
#print axioms entropyCore_loss_markov
#print axioms quantitative_core_local
#print axioms ensemble_jensen_accuracy
#print axioms empirical_bounds_simultaneously
#print axioms two_error_events
#print axioms LifelongPath
#print axioms LifelongEnsemblePath

end LearningDynamics

namespace LearningDynamics

def entropyContribution (C : ℕ) (x : ℝ) : ℝ := Real.negMulLog x / Real.log C

theorem entropyContribution_le {C : ℕ} (hC : 2 ≤ C) (p : Law C) (a : Fin C) :
    entropyContribution C (p.prob a) ≤ entropy p :=
  div_le_div_of_nonneg_right (Finset.single_le_sum
    (fun b _ => Real.negMulLog_nonneg (p.nonneg b) (p.le_one b)) (Finset.mem_univ a))
    (log_card_pos hC).le

private theorem entropyContribution_uniform {C : ℕ} (hC : 2 ≤ C) :
    entropyContribution C (1/(C : ℝ)) = 1/(C : ℝ) := by
  have hC₀ : 0 < (C : ℝ) := by positivity
  unfold entropyContribution Real.negMulLog
  rw [Real.log_div one_ne_zero hC₀.ne',Real.log_one,zero_sub]
  field_simp [(log_card_pos hC).ne']

private theorem entropyContribution_segment {C : ℕ} (hC : 2 ≤ C)
    {a b x : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) (hx : x ∈ Set.Icc a b) :
    min (entropyContribution C a) (entropyContribution C b) ≤ entropyContribution C x := by
  have hc := Real.concaveOn_negMulLog.ge_on_segment ha (ha.trans hab)
    (by rwa [segment_eq_Icc hab] : x ∈ segment ℝ a b)
  rcases le_total (Real.negMulLog a) (Real.negMulLog b) with h | h
  · rw [min_eq_left h] at hc
    exact (min_le_left _ _).trans (div_le_div_of_nonneg_right hc (log_card_pos hC).le)
  · rw [min_eq_right h] at hc
    exact (min_le_right _ _).trans (div_le_div_of_nonneg_right hc (log_card_pos hC).le)

def paperCoreUpper (C K : ℕ) : ℝ :=
  max (1/2) (1-(1-1/(C : ℝ))/(K : ℝ))

def paperCoreThreshold (C K : ℕ) : ℝ :=
  min (1/(C : ℝ)) (min (entropyContribution C (paperCoreUpper C K))
      (entropyContribution C (1/(2*(K : ℝ)))))

private theorem prob_max_ge_uniform {C : ℕ} (hC : 2 ≤ C) (p : Law C)
    (a : Fin C) (ha : ∀ b, p.prob b ≤ p.prob a) : 1/(C : ℝ) ≤ p.prob a := by
  have hC₀ : 0 < (C : ℝ) := by positivity
  apply (div_le_iff₀ hC₀).mpr
  calc
    1 = ∑ b, p.prob b := p.total.symm
    _ ≤ ∑ _b : Fin C, p.prob a := Finset.sum_le_sum (fun b _ => ha b)
    _ = _ := by simp [mul_comm]

private theorem common_low_entropy_coordinate {C K : ℕ} (hC : 2 ≤ C) (p : Law C) {τ : ℝ}
    (hτ : τ < paperCoreThreshold C K) (he : entropy p < τ) (a : Fin C) :
    p.prob a < 1/(C : ℝ) ∨ paperCoreUpper C K < p.prob a := by
  by_contra! h
  have hl : 0 ≤ (1/(C : ℝ)) := by positivity
  have hf := entropyContribution_segment hC hl (h.1.trans h.2) ⟨h.1,h.2⟩
  rw [entropyContribution_uniform hC] at hf
  have hle : paperCoreThreshold C K ≤ min (1/(C : ℝ))
      (entropyContribution C (paperCoreUpper C K)) :=
    le_min (min_le_left _ _) ((min_le_right _ _).trans (min_le_left _ _))
  exact (not_lt_of_ge (hle.trans (hf.trans (entropyContribution_le hC p a)))) (he.trans hτ)

private theorem pooled_single_deficit {m C : ℕ} (hm : 0 < m) (p : Fin m → Law C)
    (r : Fin m) (a : Fin C) :
    (average hm p).prob a ≤ 1-(1-(p r).prob a)/(m : ℝ) := by
  have hm₀ : 0 < (m : ℝ) := by exact_mod_cast hm
  let A := (Finset.univ : Finset (Fin m)).erase r
  have hsum : (∑ i ∈ A, (p i).prob a) ≤ (m : ℝ) - 1 := by
    calc
      _ ≤ ∑ _i ∈ A, (1 : ℝ) := Finset.sum_le_sum fun i _ => (p i).le_one a
      _ = _ := by
        simp [A, Finset.card_erase_of_mem, Nat.cast_sub (show 1 ≤ m by omega)]
  change (∑ i, (p i).prob a)/(m : ℝ) ≤ _
  rw [← Finset.sum_erase_add _ _ (Finset.mem_univ r)]
  change ((∑ i ∈ A, (p i).prob a)+(p r).prob a)/(m : ℝ) ≤ _
  apply (div_le_iff₀ hm₀).mpr
  have heq : (1-(1-(p r).prob a)/(m : ℝ))*(m : ℝ) =
      (m : ℝ)-1+(p r).prob a := by field_simp; ring
  rw [heq]
  linarith

/-- Proposition 3.8 with the printed cutoff. Common entropies are bounded
by the native-entropy sum via nonnegativity and change of logarithmic base. -/
theorem paper_core_same_unique_label {m C K : ℕ} (hm : 0 < m) (hC : 2 ≤ C) (hmK : m ≤ K)
    (p : Fin m → Law C) (nativeEntropy : Fin m → ℝ)
    (hn : ∀ i, entropy (p i) ≤ nativeEntropy i) {τ : ℝ}
    (hτ : τ < paperCoreThreshold C K)
    (hmean : entropy (average hm p) < τ) (hsum : (∑ i, nativeEntropy i) < τ) :
    ∃ t, ∀ i a, a ≠ t → (p i).prob a < (p i).prob t := by
  have hm₀ : 0 < (m : ℝ) := by exact_mod_cast hm
  have hK₀ : 0 < (K : ℝ) := by exact_mod_cast (hm.trans_le hmK)
  have hmK' : (m : ℝ) ≤ K := by exact_mod_cast hmK
  have hC₀ : 0 < (C : ℝ) := by positivity
  have hC₂ : 2 ≤ (C : ℝ) := by exact_mod_cast hC
  have hC_inv : (1/(C : ℝ)) ≤ 1/2 :=
    div_le_div_of_nonneg_left zero_le_one (by norm_num) hC₂
  let upper := paperCoreUpper C K
  have hup : (1/2 : ℝ) ≤ upper := le_max_left _ _
  have hE (i : Fin m) : entropy (p i) < τ :=
    (hn i).trans_lt ((Finset.single_le_sum
      (fun j _ => (entropy_nonneg hC (p j)).trans (hn j)) (Finset.mem_univ i)).trans_lt hsum)
  have hmax (i : Fin m) : ∃ a, ∀ b, (p i).prob b ≤ (p i).prob a := by
    letI : Nonempty (Fin C) := ⟨⟨0,by omega⟩⟩
    obtain ⟨a,_,ha⟩ := Finset.exists_max_image Finset.univ (p i).prob Finset.univ_nonempty
    exact ⟨a,fun b => ha b (Finset.mem_univ b)⟩
  choose pick hpick using hmax
  have hlarge (i : Fin m) : upper < (p i).prob (pick i) :=
    (common_low_entropy_coordinate hC (p i) hτ (hE i) (pick i)).resolve_left
      (not_lt_of_ge (prob_max_ge_uniform hC _ _ (hpick i)))
  have hsmall (i : Fin m) {a : Fin C} (ha : a ≠ pick i) : (p i).prob a < 1/(C : ℝ) := by
    apply (common_low_entropy_coordinate hC (p i) hτ (hE i) a).resolve_right
    intro hab
    have := two_coordinates_le (p i) ha
    linarith [hlarge i]
  let i₀ : Fin m := ⟨0,hm⟩
  have hsame (r : Fin m) : pick r = pick i₀ := by
    by_contra hne
    let t := pick i₀
    let lo : ℝ := 1/(2*(K : ℝ))
    have hlo : 0 ≤ lo := by dsimp [lo]; positivity
    have hl₂ : lo ≤ 1/2 := by
      dsimp [lo]
      have hK₁ : (1 : ℝ) ≤ K := by exact_mod_cast (hm.trans_le hmK)
      exact div_le_div_of_nonneg_left zero_le_one (by norm_num) (by linarith)
    have hlower : lo ≤ (average hm p).prob t := by
      have h₁ : lo ≤ (1/2)/(m : ℝ) := by
        dsimp [lo]
        rw [← div_div]
        exact div_le_div_of_nonneg_left (by positivity) hm₀ hmK'
      change lo ≤ (∑ i, (p i).prob t)/(m : ℝ)
      exact h₁.trans (div_le_div_of_nonneg_right
        ((hup.trans (hlarge i₀).le).trans (Finset.single_le_sum
          (fun i _ => (p i).nonneg t) (Finset.mem_univ i₀))) hm₀.le)
    have hupper : (average hm p).prob t ≤ upper := by
      have hother : (p r).prob t < 1/(C : ℝ) := hsmall r (Ne.symm hne)
      apply (pooled_single_deficit hm p r t).trans
      apply le_trans _ (le_max_right (1/2 : ℝ) _)
      apply sub_le_sub_left
      exact (div_le_div_of_nonneg_left (by linarith) hm₀ hmK').trans
        (div_le_div_of_nonneg_right (by linarith) hm₀.le)
    have hpoint := entropyContribution_segment hC hlo (hl₂.trans hup) ⟨hlower,hupper⟩
    have ht : paperCoreThreshold C K ≤ min (entropyContribution C lo) (entropyContribution C upper) := by
      unfold paperCoreThreshold
      exact (min_le_right _ _).trans_eq (min_comm _ _)
    exact (not_lt_of_ge (ht.trans (hpoint.trans (entropyContribution_le hC _ t)))) (hmean.trans hτ)
  refine ⟨pick i₀,fun i a hne => ?_⟩
  rw [← hsame i] at hne ⊢
  exact (hsmall i hne).trans (lt_of_le_of_lt (hC_inv.trans hup) (hlarge i))

#print axioms paper_core_same_unique_label

end LearningDynamics

namespace LearningDynamics

/-- Native entropy vanishes exactly when common-label entropy does. This
representation invariant allows arbitrary native label counts. -/
def Ensemble.ValidNativeEntropy {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) : Prop :=
  ∀ i (x : U.domain i),
    0 ≤ U.nativeEntropy i x ∧ (U.nativeEntropy i x = 0 ↔ entropy (U.predict i x) = 0)

def Ensemble.SharedLabelAt {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) (x : X) (t : Fin C) : Prop :=
  ∀ (i : Fin U.count) (hx : x ∈ U.domain i), U.predict i ⟨x,hx⟩ = Law.point t

theorem Ensemble.active_pos_iff_covered {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) (x : X) : 0 < (U.active x).card ↔ x ∈ U.knowledgeDomain := by
  rw [Finset.card_pos, Ensemble.knowledgeDomain,Set.mem_iUnion]
  exact ⟨fun ⟨i,hi⟩ => ⟨i,U.mem_active.mp hi⟩,fun ⟨i,hi⟩ => ⟨i,U.mem_active.mpr hi⟩⟩

private theorem average_const_law {m n : ℕ} (hm : 0 < m) (p : Law n) :
    average hm (fun _ => p) = p := by
  apply Law.ext_prob
  funext a
  change (∑ _ : Fin m, p.prob a)/(m : ℝ) = p.prob a
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul]
  field_simp [show (m : ℝ) ≠ 0 by exact_mod_cast hm.ne']

theorem Ensemble.consensus_at_iff {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) (hC : 2 ≤ C) (hN : U.ValidNativeEntropy) (x : X) :
    U.localJS x = 0 ∧ U.localSumEntropy x = 0 ↔
    x ∈ U.knowledgeDomain ∧ ∃ t, U.SharedLabelAt x t := by
  by_cases hx : 0 < (U.active x).card
  · have hc := (U.active_pos_iff_covered x).mp hx
    let I := ↥(U.active x)
    let e : I ≃ Fin (U.active x).card := Fintype.equivFinOfCardEq (Fintype.card_coe (U.active x))
    let native (i : I) := U.nativeEntropy i.val ⟨x,U.mem_active.mp i.property⟩
    have hp (i : I) : 0 ≤ native i ∧ (native i = 0 ↔ entropy (U.localPredict i) = 0) :=
      hN i.val ⟨x,U.mem_active.mp i.property⟩
    have hlocal (i : I) : U.localTable x (e i) = U.localPredict i := by
      change U.localPredict (e.symm (e i)) = _
      simp
    have hrev (t : Fin C) (ht : U.SharedLabelAt x t) : U.localTable x = fun _ => Law.point t := by
      funext j
      let i := e.symm j
      exact ht i.val (U.mem_active.mp i.property)
    constructor
    · rintro ⟨hj,hs⟩
      have hz : (∑ i : I, native i) = 0 := by
        simpa only [Ensemble.localSumEntropy,if_pos hx] using hs
      have hi (i : I) : entropy (U.localPredict i) = 0 := (hp i).2.mp
        (le_antisymm ((Finset.single_le_sum (fun j _ => (hp j).1) (Finset.mem_univ i)).trans_eq hz)
          (hp i).1)
      have htable (j : Fin (U.active x).card) : entropy (U.localTable x j) = 0 := hi (e.symm j)
      have hj' : js hx (U.localTable x) = 0 := by
        simpa only [Ensemble.localJS,dif_pos hx] using hj
      obtain ⟨t,ht⟩ := zero_js_and_sum_entropy_shared hx hC (U.localTable x) hj'
        (by simp [htable])
      exact ⟨hc,t,fun j hjx => by
        let i : I := ⟨j,U.mem_active.mpr hjx⟩
        exact (hlocal i).symm.trans (ht (e i))⟩
    · rintro ⟨_,t,ht⟩
      have hres := hrev t ht
      constructor
      · simp [Ensemble.localJS,hx,js,hres,average_const_law hx,averageValue]
      · have hn (i : I) : native i = 0 := (hp i).2.mpr (by
          rw [← hlocal i,hres]
          exact entropy_point t)
        simpa only [Ensemble.localSumEntropy,if_pos hx] using
          (show (∑ i : I, native i) = 0 by simp [hn])
  · have hnot : x ∉ U.knowledgeDomain := fun h => hx ((U.active_pos_iff_covered x).mpr h)
    simp only [Ensemble.localSumEntropy,if_neg hx,one_ne_zero,and_false,hnot,false_and]

private theorem lintegral_ofReal_zero_iff {X : Type*} [MeasurableSpace X] (μ : Measure X)
    (f : X → ℝ) (hf : Measurable f) (h₀ : ∀ x, 0 ≤ f x) :
    (∫⁻ x, ENNReal.ofReal (f x) ∂μ) = 0 ↔ ∀ᵐ x ∂μ, f x = 0 := by
  rw [lintegral_eq_zero_iff hf.ennreal_ofReal]
  constructor
  · intro hh
    filter_upwards [hh] with x hx
    exact le_antisymm (ENNReal.ofReal_eq_zero.mp hx) (h₀ x)
  · intro hh
    filter_upwards [hh] with x hx
    simp [hx]

theorem Ensemble.sharedLabel_ae_iff_charts {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) (μ : Measure X) (F : X → Fin C) :
    (∀ᵐ x ∂μ, U.SharedLabelAt x (F x)) ↔
      ∀ i, ∀ᵐ x ∂μ.restrict (U.domain i),
        ∀ hx : x ∈ U.domain i, U.predict i ⟨x,hx⟩ = Law.point (F x) := by
  constructor
  · intro h i
    rw [ae_restrict_iff' (U.measurable_domain i)]
    filter_upwards [h] with x hx
    exact fun _ hmem => hx i hmem
  · intro h
    have hglobal (i : Fin U.count) := (ae_restrict_iff' (U.measurable_domain i)).mp (h i)
    have h' := Filter.eventually_all.mpr hglobal
    filter_upwards [h'] with x hx
    exact fun i hmem => hx i hmem hmem

/-- Theorem 3.6: zero global JS and summed native entropy are equivalent
to a.e. coverage and one deterministic label function shared by all charts. -/
theorem Ensemble.zero_totals_iff_gluing {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) (μ : Measure X) (hC : 2 ≤ C)
    (hN : U.ValidNativeEntropy) (hj : Measurable U.localJS) (hs : Measurable U.localSumEntropy) :
    ((∫⁻ x, ENNReal.ofReal (U.localJS x) ∂μ) = 0 ∧
      (∫⁻ x, ENNReal.ofReal (U.localSumEntropy x) ∂μ) = 0) ↔
      μ U.knowledgeDomainᶜ = 0 ∧ ∃ F : X → Fin C, ∀ i,
        ∀ᵐ x ∂μ.restrict (U.domain i),
          ∀ hx : x ∈ U.domain i, U.predict i ⟨x,hx⟩ = Law.point (F x) := by
  have hj₀ (x : X) : 0 ≤ U.localJS x := by
    unfold Ensemble.localJS
    by_cases h : 0 < (U.active x).card
    · rw [dif_pos h]
      exact js_nonneg h hC _
    · rw [dif_neg h]
  have hs₀ (x : X) : 0 ≤ U.localSumEntropy x := by
    unfold Ensemble.localSumEntropy
    split
    · exact Finset.sum_nonneg fun i _ => (hN i.val _).1
    · exact zero_le_one
  rw [lintegral_ofReal_zero_iff μ _ hj hj₀, lintegral_ofReal_zero_iff μ _ hs hs₀]
  constructor
  · rintro ⟨h₁,h₂⟩
    have hg : ∀ᵐ x ∂μ, x ∈ U.knowledgeDomain ∧ ∃ t, U.SharedLabelAt x t := by
      filter_upwards [h₁,h₂] with x hx hy
      exact (U.consensus_at_iff hC hN x).mp ⟨hx,hy⟩
    let F (x : X) : Fin C := if h : ∃ t, U.SharedLabelAt x t then h.choose else ⟨0,by omega⟩
    refine ⟨ae_iff.mp (hg.mono fun x hx => hx.1),F,(U.sharedLabel_ae_iff_charts μ F).mp ?_⟩
    filter_upwards [hg] with x hx
    exact (show U.SharedLabelAt x (if h : ∃ t, U.SharedLabelAt x t then h.choose else ⟨0,by omega⟩) by
      rw [dif_pos hx.2]
      exact hx.2.choose_spec)
  · rintro ⟨hcover,F,hF⟩
    have h : ∀ᵐ x ∂μ, U.localJS x = 0 ∧ U.localSumEntropy x = 0 := by
      filter_upwards [ae_iff.mpr hcover, (U.sharedLabel_ae_iff_charts μ F).mpr hF] with x hx ht
      exact (U.consensus_at_iff hC hN x).mpr ⟨hx,F x,ht⟩
    exact ⟨h.mono fun x hx => hx.1,h.mono fun x hx => hx.2⟩

#print axioms Ensemble.zero_totals_iff_gluing

end LearningDynamics

namespace LearningDynamics

theorem omegaBound_strictMonoOn {C : ℕ} (hC : 2 ≤ C) :
    StrictMonoOn (omegaBound C) (Set.Icc 0 1) := by
  intro a ha b hb hab
  unfold omegaBound
  apply div_lt_div_of_pos_right _ (log_card_pos hC)
  apply Real.qaryEntropy_strictMonoOn hC (tailMass_range hC ha.1) (tailMass_range hC hb.1)
  unfold tailMass
  rw [min_eq_left ha.2,min_eq_left hb.2]
  exact sub_lt_sub_left (Real.exp_lt_exp.mpr
    (mul_lt_mul_of_neg_left hab (neg_lt_zero.mpr (log_card_pos hC)))) _

private theorem omegaBound_inv_exists {C : ℕ} (hC : 2 ≤ C) {z : ℝ} (hz : 0 < z) (hz₁ : z < 1) :
    ∃ d ∈ Set.Icc (0 : ℝ) 1, omegaBound C d = z := by
  have hh : z ∈ Set.Icc (omegaBound C 0) (omegaBound C 1) := by rw [omegaBound_zero,omegaBound_one hC]; exact ⟨hz.le,hz₁.le⟩
  exact intermediate_value_Icc zero_le_one (omegaBound_continuous C).continuousOn hh

/-- The least inverse-envelope threshold over the finite family of native
label counts. Every selected point is strictly positive. -/
theorem mixed_inverse_cutoff_exists {C : ℕ} (hC : 2 ≤ C) {z : ℝ} (hz : 0 < z) (hz₁ : z < 1) :
    ∃ δ > 0, ∃ t ∈ Finset.Icc 2 C, omegaBound t δ = z ∧
      ∀ n ∈ Finset.Icc 2 C, ∀ e ∈ Set.Ico (0 : ℝ) δ, omegaBound n e < z := by
  classical
  let I := Finset.Icc 2 C
  have hex (n : ℕ) (hn : n ∈ I) : ∃ d ∈ Set.Icc (0 : ℝ) 1, omegaBound n d = z :=
    omegaBound_inv_exists (Finset.mem_Icc.mp hn).1 hz hz₁
  let d (n : ℕ) := if h : n ∈ I then (hex n h).choose else 1
  have hd (n : ℕ) (hn : n ∈ I) : d n ∈ Set.Icc (0 : ℝ) 1 ∧ omegaBound n (d n) = z := by
    simpa only [d,dif_pos hn] using (hex n hn).choose_spec
  have hdpos (n : ℕ) (hn : n ∈ I) : 0 < d n := by
    by_contra! hn'
    have hzero : d n = 0 := le_antisymm hn' (hd n hn).1.1
    have eq := (hd n hn).2
    rw [hzero,omegaBound_zero] at eq
    linarith
  let A := I.image d
  have hc : C ∈ I := Finset.mem_Icc.mpr ⟨hC,le_rfl⟩
  let δ := A.min' (⟨d C,Finset.mem_image_of_mem d hc⟩ : A.Nonempty)
  obtain ⟨t,ht,he⟩ := Finset.mem_image.mp (show δ ∈ A from Finset.min'_mem _ _)
  refine ⟨δ,he ▸ hdpos t ht,t,ht,he ▸ (hd t ht).2,?_⟩
  intro n hn e hn'
  have hδn : δ ≤ d n := Finset.min'_le A _ (Finset.mem_image_of_mem d hn)
  have he' : e < d n := hn'.2.trans_le hδn
  rw [← (hd n hn).2]
  exact omegaBound_strictMonoOn (Finset.mem_Icc.mp hn).1
    ⟨hn'.1,he'.le.trans (hd n hn).1.2⟩ (hd n hn).1 he'

theorem common_logLoss_le_native {n C : ℕ} (hn : 2 ≤ n) (hnC : n ≤ C)
    (q : Law n) (p : Law C) (a : Fin n) (t : Fin C) (hmatch : q.prob a = p.prob t) :
    logLoss p t ≤ logLoss q a := by
  unfold logLoss
  rw [hmatch]
  have h := Real.log_le_log (show 0 < (n : ℝ) by positivity) (show (n : ℝ) ≤ (C : ℝ) by exact_mod_cast hnC)
  exact div_le_div_of_nonneg_left (neg_nonneg.mpr (Real.log_nonpos (p.nonneg t) (p.le_one t)))
    (log_card_pos hn) h

/-- Native models may have different label counts; their native losses
dominate the common-label losses at the true coordinate. This lemma
does not require the fitted non-true coordinates to be positive. -/
theorem pooledEntropy_le_omega_native {m C : ℕ} (hm : 0 < m) (hC : 2 ≤ C)
    (p : Fin m → Law C) (t : Fin C) (hp : ∀ i, 0 < (p i).prob t) (e : Fin m → ℝ)
    (hle : ∀ i, logLoss (p i) t ≤ e i) :
    entropy (average hm p) ≤ omegaBound C (∑ i, e i) := by
  have hsum : ensembleLoss p t ≤ ∑ i, e i :=
    Finset.sum_le_sum fun i _ => hle i
  have hnonneg := ensembleLoss_nonneg hC p t
  exact (pooledEntropy_le_omega_sumLoss hm hC p t hp).trans
    (omegaBound_monotoneOn hC hnonneg (hnonneg.trans hsum) hsum)

/-- The local mixed-label implication in the second half of Theorem 3.14.
A singleton head has native entropy zero; other heads obey their own
quantitative bound. The pooled prediction uses the global label count. -/
theorem mixed_core_cutoff {C K : ℕ} (hC : 2 ≤ C) (hK : 0 < K) {τ : ℝ}
    (hτ : 0 < τ) (hτ₁ : τ < 1) :
    ∃ δ > 0, (∃ t ∈ Finset.Icc 2 C, omegaBound t δ = τ/(K : ℝ)) ∧
    ∀ {m : ℕ} (hm : 0 < m), m ≤ K → ∀ (p : Fin m → Law C) (t : Fin C),
      (∀ i, 0 < (p i).prob t) → ∀ e H : Fin m → ℝ,
      (∀ i, logLoss (p i) t ≤ e i) →
      (∀ i, H i = 0 ∨ ∃ n ∈ Finset.Icc 2 C, H i ≤ omegaBound n (e i)) →
      (∑ i, e i) < δ →
      max (entropy (average hm p)) (∑ i, H i) < τ := by
  have hK₀ : 0 < (K : ℝ) := by exact_mod_cast hK
  have hK₁ : (1 : ℝ) ≤ K := by exact_mod_cast hK
  have hz : 0 < τ/(K : ℝ) := div_pos hτ hK₀
  have hz₁ : τ/(K : ℝ) < 1 := (div_lt_iff₀ hK₀).mpr (by linarith)
  obtain ⟨δ,hδ,t,ht,hwt,hlow⟩ := mixed_inverse_cutoff_exists hC hz hz₁
  refine ⟨δ,hδ,⟨t,ht,hwt⟩,?_⟩
  intro m hm hmK p label hp e H hle hH he
  have e0 (i : Fin m) : 0 ≤ e i := (logLoss_nonneg hC (p i) label).trans (hle i)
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

#print axioms mixed_core_cutoff

end LearningDynamics

namespace LearningDynamics

def zeroExtendedProb {n C : ℕ} (embedding : Fin n ↪ Fin C) (p : Law n) (b : Fin C) : ℝ :=
  if hb : ∃ a, embedding a = b then p.prob hb.choose else 0

@[simp] theorem zeroExtendedProb_on_label {n C : ℕ} (e : Fin n ↪ Fin C) (p : Law n) (a : Fin n) :
    zeroExtendedProb e p (e a) = p.prob a := by
  unfold zeroExtendedProb
  have h : ∃ i, e i = e a := ⟨a,rfl⟩
  rw [dif_pos h]
  exact congrArg p.prob (e.injective h.choose_spec)

private theorem sum_zeroExtended {n C : ℕ} (e : Fin n ↪ Fin C) (p : Law n)
    (f : ℝ → ℝ) (hf : f 0 = 0) :
    (∑ b, f (zeroExtendedProb e p b)) = ∑ a, f (p.prob a) := by
  let A := (Finset.univ : Finset (Fin n)).map e
  rw [← Finset.sum_subset (Finset.subset_univ A)]
  · simp [A]
  · intro b _ hb
    have he : ¬ ∃ a, e a = b := by
      intro h
      obtain ⟨a,rfl⟩ := h
      exact hb (Finset.mem_map.mpr ⟨a,Finset.mem_univ _,rfl⟩)
    simp [zeroExtendedProb,he,hf]

def Law.zeroExtend {n C : ℕ} (e : Fin n ↪ Fin C) (p : Law n) : Law C where
  prob := zeroExtendedProb e p
  nonneg b := by unfold zeroExtendedProb; split <;> first | exact p.nonneg _ | exact le_rfl
  total := (sum_zeroExtended e p id rfl).trans p.total

theorem entropyRaw_zeroExtend {n C : ℕ} (e : Fin n ↪ Fin C) (p : Law n) :
    entropyRaw (p.zeroExtend e).prob = entropyRaw p.prob :=
  sum_zeroExtended e p Real.negMulLog Real.negMulLog_zero

private theorem zeroExtend_card_le {n C : ℕ} (e : Fin n ↪ Fin C) : n ≤ C := by
  simpa using Fintype.card_le_of_injective e e.injective

theorem entropy_zeroExtend_eq {n C : ℕ} (hn : 2 ≤ n) (e : Fin n ↪ Fin C)
    (p : Law n) : entropy (p.zeroExtend e) = (Real.log n/Real.log C)*entropy p := by
  unfold entropy
  rw [entropyRaw_zeroExtend]
  field_simp [(log_card_pos hn).ne', (log_card_pos (hn.trans (zeroExtend_card_le e))).ne']

theorem entropy_zeroExtend_le_native {n C : ℕ} (hC : 2 ≤ C) (e : Fin n ↪ Fin C)
    (p : Law n) : entropy (p.zeroExtend e) ≤ entropy p := by
  have hz : 0 < n := by
    obtain ⟨i,_⟩ := exists_positive_coordinate p
    exact Nat.zero_lt_of_lt i.isLt
  rcases eq_or_lt_of_le (show 1 ≤ n by omega) with he | hn
  · subst n
    have h1 : p.prob 0 = 1 := by simpa using p.total
    unfold entropy
    rw [entropyRaw_zeroExtend]
    simp [entropyRaw,h1]
  · have hn' : 2 ≤ n := by omega
    rw [entropy_zeroExtend_eq hn']
    have hl : Real.log (n : ℝ) ≤ Real.log (C : ℝ) :=
      Real.log_le_log (by positivity) (by exact_mod_cast zeroExtend_card_le e)
    exact mul_le_of_le_one_left (entropy_nonneg hn' p)
      ((div_le_iff₀ (log_card_pos hC)).mpr (by simpa using hl))

theorem entropy_zeroExtend_eq_zero_iff {n C : ℕ} (hC : 2 ≤ C) (e : Fin n ↪ Fin C)
    (p : Law n) : entropy (p.zeroExtend e) = 0 ↔ entropy p = 0 := by
  have hz : 0 < n := by
    obtain ⟨i,_⟩ := exists_positive_coordinate p
    exact Nat.zero_lt_of_lt i.isLt
  rcases eq_or_lt_of_le (show 1 ≤ n by omega) with he | hn
  · subst n
    have h1 : p.prob 0 = 1 := by simpa using p.total
    unfold entropy
    rw [entropyRaw_zeroExtend]
    simp [entropyRaw,h1]
  · have hn' : 2 ≤ n := by omega
    rw [entropy_zeroExtend_eq hn', mul_eq_zero]
    exact or_iff_right (div_pos (log_card_pos hn') (log_card_pos hC)).ne'

#print axioms entropy_zeroExtend_le_native
#print axioms entropy_zeroExtend_eq_zero_iff

end LearningDynamics

namespace LearningDynamics

/-- The unique maximizer on the actual restricted-domain core, using the
threshold in Proposition 3.8 and the global bound on active model count. -/
theorem Ensemble.core_common_unique_label {X : Type*} [MeasurableSpace X] {C K : ℕ}
    (U : Ensemble (X := X) C) (hC : 2 ≤ C) (hK : U.activeModels.card ≤ K)
    (hNative : ∀ i (x : U.domain i), entropy (U.predict i x) ≤ U.nativeEntropy i x)
    {τ : ℝ} (hτ : τ < paperCoreThreshold C K)
    (x : X) (hx : x ∈ U.core τ) :
    ∃ t, ∀ i (hi : x ∈ U.domain i), ∀ a, a ≠ t →
      (U.predict i ⟨x,hi⟩).prob a < (U.predict i ⟨x,hi⟩).prob t := by
  have hC₀ : 0 < (C : ℝ) := by positivity
  have hC₂ : (2 : ℝ) ≤ C := by exact_mod_cast hC
  have hτ₁ : τ < 1 := (hτ.trans_le (min_le_left _ _)).trans_le
    ((div_le_iff₀ hC₀).mpr (by linarith))
  have ha : 0 < (U.active x).card :=
    (U.active_pos_iff_covered x).mpr (U.core_covered hτ₁ hx)
  have hKx : (U.active x).card ≤ K := (U.active_card_le x).trans hK
  let I := ↥(U.active x)
  let eqv : I ≃ Fin (U.active x).card := Fintype.equivFinOfCardEq (Fintype.card_coe (U.active x))
  let native (i : I) : ℝ := U.nativeEntropy i.val ⟨x,U.mem_active.mp i.property⟩
  have hc₁ : U.localMeanEntropy x < τ := (le_max_left _ _).trans_lt hx
  have hc₂ : U.localSumEntropy x < τ := (le_max_right _ _).trans_lt hx
  have hm : entropy (average ha (U.localTable x)) < τ := by
    simpa only [Ensemble.localMeanEntropy,dif_pos ha] using hc₁
  have hs : (∑ i, native (eqv.symm i)) < τ := by
    rw [eqv.symm.sum_comp]
    simpa only [Ensemble.localSumEntropy,if_pos ha] using hc₂
  have hN (i : Fin (U.active x).card) : entropy (U.localTable x i) ≤ native (eqv.symm i) :=
    hNative (eqv.symm i).val ⟨x,U.mem_active.mp (eqv.symm i).property⟩
  obtain ⟨t,ht⟩ := paper_core_same_unique_label ha hC hKx (U.localTable x)
    (fun i => native (eqv.symm i)) hN hτ hm hs
  refine ⟨t,fun i hi a hne => ?_⟩
  let j : I := ⟨i,U.mem_active.mpr hi⟩
  have he (b : Fin C) : (U.localTable x (eqv j)).prob b = (U.predict i ⟨x,hi⟩).prob b := by
    change (U.localPredict (eqv.symm (eqv j))).prob b = _
    rw [Equiv.symm_apply_apply]
    rfl
  simpa only [he] using ht (eqv j) a hne

#print axioms Ensemble.core_common_unique_label

end LearningDynamics

namespace LearningDynamics

/-- The global mass estimate from a verified local loss cutoff.
The product form is equivalent to the quotient bound when the cutoff
is positive and finite. -/
theorem ensemble_core_mass_from_cutoff {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) (μ : Measure X) (E : X → ℝ≥0∞) (hE : Measurable E)
    (τ : ℝ) (δ : ℝ≥0∞) (hsmall : ∀ x, E x < δ → x ∈ U.core τ) :
    δ * μ (U.core τ)ᶜ ≤ ∫⁻ x, E x ∂μ := by
  calc
    _ ≤ δ * μ {x | δ ≤ E x} := by
      gcongr
      intro x hx
      exact le_of_not_gt fun h => hx (hsmall x h)
    _ ≤ _ := mul_meas_ge_le_lintegral hE δ

/-- Native-entropy dominance yields the pooled inequality in §3.14,
including points outside all domains. -/
theorem Ensemble.mean_le_localJS_add_native {X : Type*} [MeasurableSpace X] {C : ℕ}
    (U : Ensemble (X := X) C) (hC : 2 ≤ C)
    (hNative : ∀ i (x : U.domain i), entropy (U.predict i x) ≤ U.nativeEntropy i x)
    (x : X) :
    U.localMeanEntropy x ≤ U.localJS x + U.localSumEntropy x := by
  by_cases ha : 0 < (U.active x).card
  · let I := ↥(U.active x)
    let eqv : I ≃ Fin (U.active x).card := Fintype.equivFinOfCardEq (Fintype.card_coe (U.active x))
    let native (i : I) : ℝ := U.nativeEntropy i.val ⟨x,U.mem_active.mp i.property⟩
    have hN (i : Fin (U.active x).card) : entropy (U.localTable x i) ≤ native (eqv.symm i) :=
      hNative (eqv.symm i).val ⟨x,U.mem_active.mp (eqv.symm i).property⟩
    have hv : (∑ i, entropy (U.localTable x i)) ≤ U.localSumEntropy x := by
      calc
        _ ≤ ∑ i, native (eqv.symm i) := Finset.sum_le_sum fun i _ => hN i
        _ = _ := by rw [eqv.symm.sum_comp]; simp only [Ensemble.localSumEntropy,if_pos ha]; rfl
    have hcard : (1 : ℝ) ≤ (U.active x).card := by exact_mod_cast ha
    have hdiv : averageValue (fun i => entropy (U.localTable x i)) ≤ U.localSumEntropy x := by
      exact (div_le_self (Finset.sum_nonneg (fun i _ => entropy_nonneg hC _)) hcard).trans hv
    simp only [Ensemble.localMeanEntropy,Ensemble.localJS,dif_pos ha,js]
    linarith
  · simp [Ensemble.localMeanEntropy,Ensemble.localJS,Ensemble.localSumEntropy,
      ha]

#print axioms ensemble_core_mass_from_cutoff
#print axioms Ensemble.mean_le_localJS_add_native

end LearningDynamics
