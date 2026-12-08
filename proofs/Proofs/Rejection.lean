import Mathlib

/-!
The rejection walk step of `Mode::Rejection` in `crates/fn2v-core/src/walk.rs`, over the reals.

At current node `v`, with neighbors `ι`, edge weights `w` and node2vec biases `a`, node2vec steps to
`x` with probability `w x * a x / ∑ y, w y * a y`. One round of the sampler:

* with probability `E / (E + M * W)`, returns a neighbor drawn ∝ `e` (the folded outlier mass);
* otherwise proposes `x ∝ w x` and accepts with probability `min (a x) M / M`
  (`u < a x` for `u` uniform on `[0, M)`).

Rounds repeat until one returns. The theorems show that the loop returns exactly the node2vec
distribution, and that the code's envelope, floor and outlier mass satisfy the hypotheses.
f32 rounding and the RNG are not modeled.
-/

open Finset

namespace Fn2v.Rejection

variable {ι : Type*} [Fintype ι]

noncomputable def round (w a e : ι → ℝ) (M : ℝ) (x : ι) : ℝ :=
  let W := ∑ y, w y
  let E := ∑ y, e y
  E / (E + M * W) * (e x / E) + M * W / (E + M * W) * (w x / W) * (min (a x) M / M)

theorem round_eq (w a e : ι → ℝ) (M : ℝ) (hM : 0 < M) (hW : 0 < ∑ y, w y)
    (he : ∀ x, 0 ≤ e x) (hmass : ∀ x, e x + w x * min (a x) M = w x * a x) (x : ι) :
    round w a e M x = w x * a x / (∑ y, e y + M * ∑ y, w y) := by
  have hE : 0 ≤ ∑ y, e y := sum_nonneg fun y _ => he y
  have hden : 0 < ∑ y, e y + M * ∑ y, w y := add_pos_of_nonneg_of_pos hE (mul_pos hM hW)
  rw [← hmass x]
  unfold round
  rcases hE.eq_or_lt with h0 | hpos
  · have hx : e x = 0 := (sum_eq_zero_iff_of_nonneg fun y _ => he y).1 h0.symm x (mem_univ x)
    rw [← h0, hx]
    field_simp
  · field_simp

theorem loop_eq (r : ι → ℝ) (hs : 0 < ∑ y, r y) (hs1 : ∑ y, r y ≤ 1) (x : ι) :
    ∑' k : ℕ, (1 - ∑ y, r y) ^ k * r x = r x / ∑ y, r y := by
  rw [tsum_mul_right, tsum_geometric_of_lt_one (by linarith) (by linarith), sub_sub_cancel]
  field_simp

theorem sampler_exact (w a e : ι → ℝ) (M : ℝ) (hM : 0 < M) (hw : ∀ x, 0 ≤ w x)
    (hW : 0 < ∑ y, w y) (hpos : 0 < ∑ y, w y * a y)
    (he : ∀ x, 0 ≤ e x) (hmass : ∀ x, e x + w x * min (a x) M = w x * a x) (x : ι) :
    ∑' k : ℕ, (1 - ∑ y, round w a e M y) ^ k * round w a e M x
      = w x * a x / ∑ y, w y * a y := by
  set D := ∑ y, e y + M * ∑ y, w y
  have hD : 0 < D :=
    add_pos_of_nonneg_of_pos (sum_nonneg fun y _ => he y) (mul_pos hM hW)
  have hr : ∀ y, round w a e M y = w y * a y / D := round_eq w a e M hM hW he hmass
  have hsum : ∑ y, round w a e M y = (∑ y, w y * a y) / D := by
    simp_rw [hr, ← sum_div]
  have hle : ∑ y, w y * a y ≤ D := by
    calc ∑ y, w y * a y = ∑ y, (e y + w y * min (a y) M) := by simp_rw [hmass]
      _ ≤ ∑ y, (e y + w y * M) :=
          sum_le_sum fun y _ => by gcongr; exacts [hw y, min_le_right _ _]
      _ = D := by rw [sum_add_distrib, ← sum_mul, mul_comm]
  rw [loop_eq _ (by rw [hsum]; positivity) (by rw [hsum, div_le_one hD]; exact hle), hr, hsum]
  field_simp

-- The code's outlier mass: all of it on the previous node `t`, `w t * (a t - M)⁺`.
omit [Fintype ι] in
theorem outlier_mass [DecidableEq ι] (w a : ι → ℝ) (M : ℝ) (t : ι)
    (hbound : ∀ x, x ≠ t → a x ≤ M) (x : ι) :
    (if x = t then w t * max (a t - M) 0 else 0) + w x * min (a x) M = w x * a x := by
  by_cases h : x = t
  · subst h
    simp only [↓reduceIte]
    rcases le_total (a x) M with h' | h'
    · rw [max_eq_right (by linarith), min_eq_left h']
      ring
    · rw [max_eq_left (by linarith), min_eq_right h']
      ring
  · simp only [h, ↓reduceIte]
    rw [min_eq_left (hbound x h)]
    ring

-- On a directed graph `t` may not be a neighbor of `v`; then nothing is folded.
omit [Fintype ι] in
theorem no_outlier_mass (w a : ι → ℝ) (M : ℝ) (hbound : ∀ x, a x ≤ M) (x : ι) :
    (0 : ℝ) + w x * min (a x) M = w x * a x := by
  rw [min_eq_left (hbound x)]
  ring

-- `u < floor ∨ u < a` (the code's shortcut) accepts exactly when `u < a`.
theorem floor_shortcut (u floor a : ℝ) (h : floor ≤ a) : (u < floor ∨ u < a) ↔ u < a :=
  ⟨fun h' => h'.elim (fun hu => lt_of_lt_of_le hu h) id, Or.inr⟩

/-! Biases of neighbors other than `t` lie in `[min invq 1, max invq 1]`, the code's floor and
envelope. -/

-- node2vec: 1 if `x` is a neighbor of `t`, else `1/q`.
noncomputable def alpha (invq : ℝ) (edge : Prop) [Decidable edge] : ℝ := if edge then 1 else invq

theorem alpha_bounds (invq : ℝ) (edge : Prop) [Decidable edge] :
    min invq 1 ≤ alpha invq edge ∧ alpha invq edge ≤ max invq 1 := by
  unfold alpha
  split_ifs <;> simp

-- node2vec+ (`Sampler::alpha` with thresholds): `wtx` is w(t, x) (0 if no edge), `thx` and `thv`
-- the noise thresholds of `x` and `v`, `wvx` is w(v, x).
noncomputable def alphaPlus (invq wtx thx wvx thv : ℝ) : ℝ :=
  if 0 < wtx ∧ thx ≤ wtx then 1
  else if wvx < thv then min invq 1
  else invq + (1 - invq) * (if 0 < wtx then wtx / thx else 0)

theorem alphaPlus_bounds (invq wtx thx wvx thv : ℝ) :
    min invq 1 ≤ alphaPlus invq wtx thx wvx thv ∧ alphaPlus invq wtx thx wvx thv ≤ max invq 1 := by
  unfold alphaPlus
  split_ifs with h1 h2 h3
  · simp
  · exact ⟨le_rfl, min_le_max⟩
  · -- `wtx / thx` lies in (0, 1), so the bias is a convex combination of `invq` and 1.
    have hlt : wtx < thx := lt_of_not_ge fun hge => h1 ⟨h3, hge⟩
    have hth : 0 < thx := lt_trans h3 hlt
    set r := wtx / thx
    have hr0 : 0 ≤ r := div_nonneg h3.le hth.le
    have hr1 : r ≤ 1 := (div_le_one hth).2 hlt.le
    have hc : invq + (1 - invq) * r = (1 - r) * invq + r * 1 := by ring
    rw [hc]
    constructor
    · calc min invq 1 = (1 - r) * min invq 1 + r * min invq 1 := by ring
        _ ≤ (1 - r) * invq + r * 1 := by
            gcongr <;> first | exact min_le_left _ _ | exact min_le_right _ _
    · calc (1 - r) * invq + r * 1 ≤ (1 - r) * max invq 1 + r * max invq 1 := by
            gcongr <;> first | exact le_max_left _ _ | exact le_max_right _ _
        _ = max invq 1 := by ring
  · simp

end Fn2v.Rejection
