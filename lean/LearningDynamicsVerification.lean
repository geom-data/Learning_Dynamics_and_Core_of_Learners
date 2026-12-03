import LearningDynamics
import LearningDynamicsSupplement

open scoped Topology
open Asymptotics

namespace LearningDynamics

/-- The quantitative bound and the sharp asymptotic use the same envelope. -/
theorem omegaBound_eq_supplement {n : ℕ} (hn : 2 ≤ n) (s : ℝ) :
    omegaBound n s = LearningDynamics312.omega (n : ℝ) s := by
  have h : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
  have hc : ((n - 1 : ℤ) : ℝ) = (n : ℝ) - 1 := by push_cast; rfl
  have hq : tailMass n s = LearningDynamics312.qTerm (n : ℝ) s := by
    unfold tailMass LearningDynamics312.qTerm
    rw [Real.rpow_def_of_pos h, mul_neg, neg_mul]
  unfold omegaBound LearningDynamics312.omega
  rw [← hq]
  unfold Real.qaryEntropy Real.binEntropy Real.negMulLog
  rw [hc, Real.log_inv, Real.log_inv]
  ring

/-- Proposition 2.7 on the original package's envelope. -/
theorem omegaBound_small_loss {n : ℕ} (hn : 2 ≤ n) :
    (fun s => omegaBound n s - s * Real.log (1 / s)) =O[𝓝[>] (0 : ℝ)] (fun s => s) := by
  have h : (2 : ℝ) ≤ n := by exact_mod_cast hn
  simpa only [omegaBound_eq_supplement hn] using LearningDynamics312.omega_small_loss h

end LearningDynamics

#print axioms LearningDynamics.omegaBound_small_loss
