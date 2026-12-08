import Mathlib

/-!
`Rng::below` in `crates/fn2v-core/src/rng.rs`: Lemire's nearly divisionless bounded integer.

With `N = 2^32` and a bound `n` in `[1, N)`, one attempt takes the top 32 bits `r` of a 64-bit
draw, forms `m = r * n` (below `2^64`, so no overflow), and returns `m >> 32 = m / N` unless
`m & 0xFFFF_FFFF = m % N` is below `threshold = (N - n) % n`, in which case it draws again.
The fast path skips the threshold when `m % N ≥ n`.

Over the `N` equally likely values of `r`, every output `k < n` is returned by exactly `N / n` of
them, so the accepted output is exactly uniform. This is integer arithmetic, so nothing is lost to
rounding; only the RNG's own uniformity is assumed.
-/

open Finset

namespace Fn2v.Lemire

def attempt (N n r : ℕ) : Option ℕ :=
  if (N - n) % n ≤ r * n % N then some (r * n / N) else none

theorem threshold_eq (N n : ℕ) (h : n ≤ N) : (N - n) % n = N % n := by
  conv_rhs => rw [← Nat.sub_add_cancel h]
  simp

-- The fast path `m % N ≥ n` never rejects a value the threshold would accept, or the reverse.
theorem fast_path (N n low : ℕ) (hn : 0 < n) (h : n ≤ low) : (N - n) % n ≤ low :=
  le_trans (Nat.mod_lt _ hn).le h

theorem output_lt (N n r : ℕ) (hn : 0 < n) (hr : r < N) (k : ℕ)
    (h : attempt N n r = some k) : k < n := by
  unfold attempt at h
  split_ifs at h
  cases h
  have hN : 0 < N := lt_of_le_of_lt (Nat.zero_le r) hr
  have := Nat.mul_lt_mul_of_pos_right hr hn
  rw [Nat.div_lt_iff_lt_mul hN]
  linarith

private theorem ceil_le (b n r : ℕ) (hn : 0 < n) : (b + n - 1) / n ≤ r ↔ b ≤ r * n := by
  rw [Nat.div_le_iff_le_mul_add_pred hn, mul_comm]
  omega

-- `attempt` returns `k` exactly when `k * N + N % n ≤ r * n < (k + 1) * N`.
private theorem attempt_iff (N n r k : ℕ) (hN : 0 < N) (hnN : n ≤ N) :
    attempt N n r = some k ↔ k * N + N % n ≤ r * n ∧ r * n < k * N + N := by
  unfold attempt
  rw [threshold_eq N n hnN]
  generalize r * n = m
  have hdm := Nat.div_add_mod m N
  have hmod := Nat.mod_lt m hN
  generalize m / N = q at hdm
  generalize m % N = s at hdm hmod
  subst hdm
  constructor
  · intro h
    split_ifs at h with hacc
    cases h
    constructor <;> nlinarith
  · rintro ⟨h1, h2⟩
    rw [mul_comm k N] at h1 h2
    have hq : q = k := by
      rcases lt_trichotomy q k with h | h | h
      · have : (q + 1) * N ≤ k * N := Nat.mul_le_mul_right N h
        rw [add_mul, one_mul, mul_comm q N, mul_comm k N] at this
        omega
      · exact h
      · have : (k + 1) * N ≤ q * N := Nat.mul_le_mul_right N h
        rw [add_mul, one_mul, mul_comm q N, mul_comm k N] at this
        omega
    subst hq
    have hs : N % n ≤ s := by omega
    simp [hs]

theorem uniform (N n k : ℕ) (hn : 0 < n) (hnN : n ≤ N) (hk : k < n) :
    #{r ∈ range N | attempt N n r = some k} = N / n := by
  have hN : 0 < N := lt_of_lt_of_le hn hnN
  have hsplit : n * (N / n) + N % n = N := Nat.div_add_mod N n
  generalize hc : N / n = c at hsplit
  generalize hlo : k * N + N % n = lo
  have hset : {r ∈ range N | attempt N n r = some k}
      = Ico ((lo + n - 1) / n) ((lo + n - 1) / n + c) := by
    ext r
    have hcl : (lo + n - 1) / n ≤ r ↔ lo ≤ r * n := ceil_le lo n r hn
    have hcu : (lo + n - 1) / n + c ≤ r ↔ lo + n * c ≤ r * n := by
      rw [← ceil_le _ n r hn, show lo + n * c + n - 1 = (lo + n - 1) + n * c by omega,
        Nat.add_mul_div_left _ _ hn]
    simp only [mem_filter, mem_range, mem_Ico, attempt_iff N n r k hN hnN]
    have hkN : (k + 1) * N ≤ n * N := Nat.mul_le_mul_right N hk
    constructor
    · rintro ⟨-, h1, h2⟩
      refine ⟨hcl.2 (by omega), lt_of_not_ge fun h' => ?_⟩
      have := hcu.1 h'
      omega
    · rintro ⟨h1, h2⟩
      have hlo' := hcl.1 h1
      have hhi : r * n < lo + n * c := lt_of_not_ge fun h' => absurd (hcu.2 h') (not_le.2 h2)
      refine ⟨?_, by omega, by omega⟩
      by_contra hge
      have : N * n ≤ r * n := Nat.mul_le_mul_right n (not_lt.1 hge)
      nlinarith
  rw [hset, Nat.card_Ico]
  omega

end Fn2v.Lemire
