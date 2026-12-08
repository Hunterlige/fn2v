import Mathlib

/-!
`build_alias` and `sample_alias` in `crates/fn2v-core/src/graph.rs`: Vose's alias method, over the
reals.

`build_alias` scales the weights to `scaled i = k * w i / W` (mean 1), then repeatedly pairs a
pending `s` with `scaled s < 1` (the `small` stack) with a pending `l` with `scaled l ≥ 1` (the
`large` stack): column `s` gets `prob s = scaled s` and `alias s = l`, and `l` gives up the
`1 - scaled s` that column `s` borrowed. Leftover entries get `prob = 1`, `alias = self`.
`alt` below is the code's `alias` (a Lean keyword). `sample_alias` picks a column `j`
uniformly and returns `j` with probability `prob j`, else `alias j`.

The proofs don't depend on stack order, so they cover any choice of `s` and `l`:

* `init_inv`, `step_inv`: the invariant holds at the start and after every pairing;
* `exists_large`: while a small entry is pending, a large one is pending too, so the loop never
  ends with entries left in `small`;
* `finish_dist`: once only large entries are pending, they are exactly 1, and the finished table
  returns `i` with probability `w i / W`.

f32 storage of `prob`, the f64 arithmetic, and the RNG are not modeled.
-/

open Finset

namespace Fn2v.Alias

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

structure State (ι : Type*) where
  scaled : ι → ℝ
  done : Finset ι
  prob : ι → ℝ
  alt : ι → ι

-- Probability mass column `j` sends to `i`.
def col (prob : ι → ℝ) (alt : ι → ι) (j i : ι) : ℝ :=
  (if j = i then prob j else 0) + (if alt j = i then 1 - prob j else 0)

theorem col_sum (prob : ι → ℝ) (alt : ι → ι) (j : ι) : ∑ i, col prob alt j i = 1 := by
  simp [col, sum_add_distrib]

def Inv (target : ι → ℝ) (st : State ι) : Prop :=
  (∀ i, ∑ j ∈ st.done, col st.prob st.alt j i + (if i ∈ st.done then 0 else st.scaled i)
      = target i) ∧
  (∀ i, i ∉ st.done → 0 ≤ st.scaled i) ∧
  (∀ j ∈ st.done, 0 ≤ st.prob j ∧ st.prob j ≤ 1)

def step (st : State ι) (s l : ι) : State ι where
  scaled := Function.update st.scaled l (st.scaled l - (1 - st.scaled s))
  done := insert s st.done
  prob := Function.update st.prob s (st.scaled s)
  alt := Function.update st.alt s l

omit [Fintype ι] in
theorem init_inv (target : ι → ℝ) (h : ∀ i, 0 ≤ target i) :
    Inv target ⟨target, ∅, fun _ => 0, id⟩ := by
  refine ⟨fun i => ?_, fun i _ => h i, by simp⟩
  simp

-- Columns already done are not touched by a step.
omit [Fintype ι] in
private theorem col_step (st : State ι) (s l j i : ι) (hj : j ≠ s) :
    col (step st s l).prob (step st s l).alt j i = col st.prob st.alt j i := by
  simp [col, step, Function.update_of_ne hj]

omit [Fintype ι] in
theorem step_inv (target : ι → ℝ) (st : State ι) (hinv : Inv target st) (s l : ι)
    (hs : s ∉ st.done) (hl : l ∉ st.done) (hsl : s ≠ l)
    (hsmall : st.scaled s < 1) (hlarge : 1 ≤ st.scaled l) :
    Inv target (step st s l) := by
  obtain ⟨hmass, hnonneg, hprob⟩ := hinv
  have hs0 := hnonneg s hs
  refine ⟨fun i => ?_, fun i hi => ?_, fun j hj => ?_⟩
  · have hsum : ∑ j ∈ (step st s l).done, col (step st s l).prob (step st s l).alt j i
        = col (step st s l).prob (step st s l).alt s i
          + ∑ j ∈ st.done, col st.prob st.alt j i := by
      simp only [step]
      rw [sum_insert hs]
      congr 1
      exact sum_congr rfl fun j hj => col_step st s l j i (by rintro rfl; exact hs hj)
    rw [hsum, ← hmass i]
    simp only [col, step, Function.update_self, mem_insert]
    by_cases his : i = s
    · subst his
      simp [hs, Ne.symm hsl]
      ring
    · by_cases hil : i = l
      · subst hil
        simp [hl, Ne.symm hsl, hsl]
        ring
      · simp [his, hil, Ne.symm his, Ne.symm hil]
  · simp only [step, mem_insert, not_or] at hi
    by_cases hil : i = l
    · subst hil
      simp [step]
      linarith
    · simp [step, Function.update_of_ne hil, hnonneg i hi.2]
  · simp only [step, mem_insert] at hj
    rcases hj with rfl | hj
    · simp [step, hs0, hsmall.le]
    · rw [show (step st s l).prob j = st.prob j from
        Function.update_of_ne (by rintro rfl; exact hs hj) _ _]
      exact hprob j hj

-- Pending entries sum to the number of pending entries.
theorem pending_sum (target : ι → ℝ) (htarget : ∑ i, target i = Fintype.card ι)
    (st : State ι) (hinv : Inv target st) :
    ∑ i ∈ univ \ st.done, st.scaled i = (#(univ \ st.done) : ℝ) := by
  have h := congrArg (fun f => ∑ i, f i) (funext hinv.1)
  simp only [sum_add_distrib] at h
  rw [sum_comm, sum_congr rfl fun j _ => col_sum st.prob st.alt j, htarget] at h
  simp only [sum_const, nsmul_eq_mul, mul_one] at h
  rw [sum_ite, sum_const_zero, zero_add, filter_not, filter_mem_eq_inter, univ_inter] at h
  have hc : (#(univ \ st.done) : ℝ) = Fintype.card ι - #st.done := by
    rw [card_sdiff_of_subset (subset_univ _), card_univ, Nat.cast_sub (card_le_univ _)]
  rw [hc, ← h]
  ring

theorem exists_large (target : ι → ℝ) (htarget : ∑ i, target i = Fintype.card ι)
    (st : State ι) (hinv : Inv target st) (s : ι) (hs : s ∉ st.done) (hsmall : st.scaled s < 1) :
    ∃ l, l ∉ st.done ∧ l ≠ s ∧ 1 ≤ st.scaled l := by
  by_contra hno
  push Not at hno
  have hlt : ∑ i ∈ univ \ st.done, st.scaled i < ∑ _i ∈ univ \ st.done, (1 : ℝ) := by
    apply sum_lt_sum
    · intro i hi
      rw [mem_sdiff] at hi
      by_cases his : i = s
      · subst his; exact hsmall.le
      · exact (hno i hi.2 his).le
    · exact ⟨s, by simp [hs], hsmall⟩
  rw [pending_sum target htarget st hinv] at hlt
  simp at hlt

def finishProb (st : State ι) (i : ι) : ℝ := if i ∈ st.done then st.prob i else 1
def finishAlias (st : State ι) (i : ι) : ι := if i ∈ st.done then st.alt i else i

-- `sample_alias`: column `j` with probability `1 / k`, then `j` w.p. `prob j`, else `alt j`.
noncomputable def sampleProb (prob : ι → ℝ) (alt : ι → ι) (i : ι) : ℝ :=
  (∑ j, col prob alt j i) / Fintype.card ι

theorem finish_dist (w : ι → ℝ) (hW : 0 < ∑ i, w i)
    (st : State ι) (hinv : Inv (fun i => Fintype.card ι * w i / ∑ j, w j) st)
    (hlarge : ∀ i, i ∉ st.done → 1 ≤ st.scaled i) (i : ι) :
    sampleProb (finishProb st) (finishAlias st) i = w i / ∑ j, w j := by
  set target := fun i => Fintype.card ι * w i / ∑ j, w j
  have hk : (0 : ℝ) < Fintype.card ι := by
    have : Nonempty ι := by
      by_contra h
      rw [not_nonempty_iff] at h
      simp at hW
    exact_mod_cast Fintype.card_pos
  have htarget : ∑ i, target i = Fintype.card ι := by
    simp only [target, ← sum_div, ← mul_sum]
    field_simp
  -- Pending entries are all ≥ 1 and sum to their count, so each is exactly 1.
  have hone : ∀ i, i ∉ st.done → st.scaled i = 1 := by
    have hs := pending_sum target htarget st hinv
    have hzero : ∑ i ∈ univ \ st.done, (st.scaled i - 1) = 0 := by
      rw [sum_sub_distrib, hs]
      simp
    intro i hi
    have := (sum_eq_zero_iff_of_nonneg fun j hj => ?_).1 hzero i (by simp [hi])
    · linarith
    · rw [mem_sdiff] at hj
      linarith [hlarge j hj.2]
  have hcol : ∀ j, col (finishProb st) (finishAlias st) j i
      = if j ∈ st.done then col st.prob st.alt j i else if j = i then 1 else 0 := by
    intro j
    by_cases hj : j ∈ st.done
    · simp [col, finishProb, finishAlias, hj]
    · simp only [col, finishProb, finishAlias, hj, ite_false]
      split_ifs <;> simp
  unfold sampleProb
  simp_rw [hcol]
  rw [sum_ite, sum_ite_eq']
  simp only [mem_filter, mem_univ, true_and]
  have hmass := hinv.1 i
  rw [show (∑ j with j ∈ st.done, col st.prob st.alt j i) = ∑ j ∈ st.done, col st.prob st.alt j i
    by rw [filter_mem_eq_inter, univ_inter]] at *
  by_cases hi : i ∈ st.done
  · simp only [hi, ite_true, add_zero] at hmass ⊢
    simp only [not_true_eq_false, ↓reduceIte, add_zero]
    rw [hmass]
    simp only [target]
    field_simp
  · simp only [hi, ite_false] at hmass ⊢
    rw [hone i hi] at hmass
    simp only [not_false_eq_true, ↓reduceIte]
    rw [hmass]
    simp only [target]
    field_simp

-- States `build_alias` can reach: the start, then any number of (small, large) pairings.
inductive Reach (target : ι → ℝ) : State ι → Prop
  | init : Reach target ⟨target, ∅, fun _ => 0, id⟩
  | step {st : State ι} {s l : ι} : Reach target st → s ∉ st.done → l ∉ st.done → s ≠ l →
      st.scaled s < 1 → 1 ≤ st.scaled l → Reach target (step st s l)

omit [Fintype ι] in
theorem reach_inv (target : ι → ℝ) (h0 : ∀ i, 0 ≤ target i) {st : State ι} :
    Reach target st → Inv target st
  | .init => init_inv target h0
  | .step h hs hl hsl hsm hla => step_inv target _ (reach_inv target h0 h) _ _ hs hl hsl hsm hla

-- Whatever order the stacks pop in, the loop ends with only large entries pending (`exists_large`),
-- and the finished table samples `i` with probability `w i / W`.
theorem build_correct (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (hW : 0 < ∑ i, w i) (st : State ι)
    (hreach : Reach (fun i => Fintype.card ι * w i / ∑ j, w j) st)
    (hlarge : ∀ i, i ∉ st.done → 1 ≤ st.scaled i) (i : ι) :
    sampleProb (finishProb st) (finishAlias st) i = w i / ∑ j, w j :=
  finish_dist w hW st
    (reach_inv _ (fun i => div_nonneg (mul_nonneg (Nat.cast_nonneg _) (hw i)) hW.le) hreach)
    hlarge i

end Fn2v.Alias
