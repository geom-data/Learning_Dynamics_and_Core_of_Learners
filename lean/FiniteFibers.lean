import UniformMGF
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic

open Set MeasureTheory
open scoped ENNReal BigOperators Function

namespace LearningDynamicsDKW

/-- Checking the integral identity on the finitely many fibers suffices
for identifying the conditional expectation of a finite observation. -/
theorem condExp_of_finite_fibers {Ω B : Type*} [MeasurableSpace Ω]
    [MeasurableSpace B] [MeasurableSingletonClass B] [Fintype B]
    (μ : Measure Ω) [IsFiniteMeasure μ] (Y : Ω → B) (hY : Measurable Y)
    (f g : Ω → ℝ) (hf : Integrable f μ) (hg : Integrable g μ)
    (hgm : AEStronglyMeasurable[MeasurableSpace.comap Y ‹MeasurableSpace B›] g μ)
    (ha : ∀ b : B, (∫ x in Y ⁻¹' {b}, g x ∂μ) = ∫ x in Y ⁻¹' {b}, f x ∂μ) :
    g =ᵐ[μ] μ[f|MeasurableSpace.comap Y ‹MeasurableSpace B›] := by
  classical
  apply ae_eq_condExp_of_forall_setIntegral_eq hY.comap_le hf
    (fun _ _ _ => hg.integrableOn) _ hgm
  intro S hS _
  obtain ⟨V,hV,rfl⟩ := MeasurableSpace.measurableSet_comap.mp hS
  let T (b : B) := Y ⁻¹' (V ∩ {b})
  have hAll : Y ⁻¹' V = ⋃ b, T b := by
    ext x
    simp only [T, mem_preimage, mem_iUnion, mem_inter_iff, mem_singleton_iff]
    exact ⟨fun h => ⟨Y x,h,rfl⟩,fun ⟨_,h,_⟩ => h⟩
  have hT (b : B) : MeasurableSet (T b) := hY (hV.inter (measurableSet_singleton b))
  have hd : Pairwise (Disjoint on T) := by
    intro b c hbc
    apply Set.disjoint_left.mpr
    intro x hb hc
    have h₁ : Y x = b := hb.2
    have h₂ : Y x = c := hc.2
    exact hbc (h₁.symm.trans h₂)
  rw [hAll, integral_iUnion_fintype hT hd (fun _ => hg.integrableOn),
    integral_iUnion_fintype hT hd (fun _ => hf.integrableOn)]
  apply Finset.sum_congr rfl
  intro b _
  by_cases hb : b ∈ V
  · have heq : V ∩ {b} = {b} := by
      ext x
      simp only [mem_inter_iff, mem_singleton_iff]
      exact ⟨And.right, fun hx => ⟨hx ▸ hb,hx⟩⟩
    simpa only [T,heq] using ha b
  · have heq : V ∩ {b} = ∅ := by
      ext x
      simp only [mem_inter_iff, mem_singleton_iff, mem_empty_iff_false, iff_false]
      rintro ⟨hx,rfl⟩
      exact hb hx
    have hz : T b = ∅ := by unfold T; rw [heq]; rfl
    rw [hz]; simp

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.condExp_of_finite_fibers
