import ReverseMartingale

open Set MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace LearningDynamicsDKW

/-- Sharp concentration for the upper uniform count-crossing event. -/
theorem sharp_uniform_count_crossing {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {n : ℕ} (hn : 0 < n)
    (U : Fin n → Ω → ℝ) (hm : ∀ i, Measurable (U i)) (hi : iIndepFun U μ)
    (h0 : ∀ i, ∀ᵐ ω ∂μ, 0 ≤ U i ω)
    (hu : ∀ i t, t ∈ Ioo (0 : ℝ) 1 → μ {ω | U i ω < t} = ENNReal.ofReal t)
    {ε : ℝ} (he : 0 ≤ ε) :
    μ (CountCrossing (fun ω i => U i ω) ε) ≤ ENNReal.ofReal (Real.exp (-2*(n : ℝ)*ε^2)) := by
  by_cases hε0 : ε = 0
  · simpa [hε0] using (measure_mono (μ := μ) (subset_univ (CountCrossing (fun ω i => U i ω) ε)))
  by_cases he1 : ε < 1
  swap
  · have hz : μ (CountCrossing (fun ω i => U i ω) ε) ≤ μ (∅ : Set Ω) := by
      apply measure_mono_ae
      filter_upwards [ae_all_iff.2 h0] with ω hω hw
      rcases hw with ⟨k,hk,hc⟩
      have hk' := Finset.mem_Icc.mp hk
      have hkn : (k : ℝ) ≤ n := by exact_mod_cast hk'.2
      have hq : (k : ℝ)/(n : ℝ)-ε ≤ 0 := by
        have hh := (div_le_one (by exact_mod_cast hn : (0:ℝ)<n)).2 hkn
        linarith
      have hz' : countLT (fun i => U i ω) ((k : ℝ)/(n : ℝ)-ε) = 0 := by
        unfold countLT
        rw [Finset.filter_false_of_mem]
        · simp
        · intro i _
          exact not_lt_of_ge (hq.trans (hω i))
      rw [hz'] at hc
      omega
    rw [measure_empty] at hz
    exact hz.trans (zero_le _)
  have he' : 0 < ε := lt_of_le_of_ne he (Ne.symm hε0)
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  let d := ⌊(n:ℝ)*ε⌋₊ + 1
  have hd : d ≤ n := by
    apply Nat.succ_le_of_lt
    exact (Nat.floor_lt (mul_nonneg hn'.le he)).2 (by nlinarith)
  have hd' : (n:ℝ)*ε < d := by
    apply (Nat.floor_lt (mul_nonneg hn'.le he)).1
    exact Nat.lt_succ_self _
  let m := n-d
  let t (k : ℕ) := ((n-min k m : ℕ) : ℝ)/(n:ℝ)-ε
  have htm : n-m = d := by dsimp [m]; omega
  have ht0 (k : ℕ) : 0 < t k := by
    have hk : d ≤ n-min k m := by have := min_le_right k m; omega
    have hk' : (d : ℝ) ≤ ((n-min k m : ℕ) : ℝ) := by exact_mod_cast hk
    dsimp [t]
    exact sub_pos.mpr ((lt_div_iff₀ hn').2 (by linarith))
  have ht1 (k : ℕ) : t k ≤ 1-ε := by
    have hk : (↑(n-min k m) : ℝ) ≤ n := by exact_mod_cast Nat.sub_le n (min k m)
    exact sub_le_sub_right ((div_le_one hn').2 hk) ε
  have hanti : Antitone t := by
    intro k j hkj
    have hk : n-min j m ≤ n-min k m := Nat.sub_le_sub_left (min_le_min_right m hkj) n
    exact sub_le_sub_right (div_le_div_of_nonneg_right (by exact_mod_cast hk) hn'.le) ε
  have hstop (k : ℕ) : t (min k m) = t k := by simp [t]
  let a := t m / 2
  have ha : 0 < a := half_pos (ht0 m)
  have hab : a < 1-ε := (half_lt_self (ht0 m)).trans_le (ht1 m)
  have hg (k : ℕ) (hk : k ≤ m) : t k ∈ Icc a (1-ε) :=
    ⟨(half_lt_self (ht0 m)).le.trans (hanti hk),ht1 k⟩
  have hcut (k : ℕ) (i : Fin n) : μ {ω | U i ω < t k} = ENNReal.ofReal (t k) :=
    hu i _ ⟨ht0 k,(ht1 k).trans_lt (by linarith)⟩
  have hsharp := uniform_finite_crossing_of_reverse_submartingale (n := n) (m := m)
    μ he' ha hab U hm hi t ht0 hg (hcut m) (fun l hl => by
      obtain ⟨𝒢,hM⟩ := uniform_reverse_count_martingale μ (m := m) U hm hi
        t ht0 hanti hstop hcut hl
      exact ⟨𝒢,hM.submartingale⟩)
  apply le_trans _ hsharp
  apply measure_mono_ae
  filter_upwards [ae_all_iff.2 h0] with ω hω hw
  rcases hw with ⟨i,hi',hcnt⟩
  have hib := Finset.mem_Icc.mp hi'
  have hi0 : 0 < (i : ℝ)/(n:ℝ)-ε := by
    by_contra! hnp
    have hz : countLT (fun i => U i ω) ((i : ℝ)/(n : ℝ)-ε) = 0 := by
      unfold countLT
      rw [Finset.filter_false_of_mem]
      · simp
      · intro j _
        exact not_lt_of_ge (hnp.trans (hω j))
    rw [hz] at hcnt
    omega
  have hid : d ≤ i := by
    apply Nat.succ_le_of_lt
    apply (Nat.floor_lt (mul_nonneg hn'.le he)).2
    have hh := (lt_div_iff₀ hn').1 (sub_pos.mp hi0)
    linarith
  have hk : n-i ≤ m := Nat.sub_le_sub_left hid n
  refine ⟨n-i,hk,?_⟩
  have ht' : t (n-i) = (i:ℝ)/(n:ℝ)-ε := by
    unfold t
    rw [min_eq_left hk, show n-(n-i)=i by omega]
  rw [ht']
  convert (show (i:ℝ) ≤ (countLT (fun j => U j ω) ((i:ℝ)/(n:ℝ)-ε) : ℝ) by
    exact_mod_cast hcnt) using 1
  · field_simp [hn'.ne']
    ring

end LearningDynamicsDKW

#print axioms LearningDynamicsDKW.sharp_uniform_count_crossing
