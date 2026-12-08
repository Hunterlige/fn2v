# Proofs

Lean 4 + Mathlib proofs about fn2v's samplers, over the reals (f32 rounding and the RNG are not modeled).

- `Proofs/Lemire.lean`: `Rng::below` in `rng.rs` is exactly uniform. For every bound `n` in `[1, 2^32)` and output `k < n`, exactly `⌊2^32 / n⌋` of the `2^32` draws return `k`; the code's threshold `(2^32 − n) % n` equals `2^32 % n` and its fast path agrees with it. Pure integer arithmetic, so only the RNG's own uniformity is assumed.
- `Proofs/Alias.lean`: `build_alias` and `sample_alias` in `graph.rs` (Vose's alias method) sample weight `i` with probability `w i / W`, for any order the `small` and `large` stacks pop in, and the loop never ends with entries left in `small`. Over the reals; the f32 `prob` table is not modeled. Covers weighted first-order steps, `precomp` tables and negative sampling.
- `Proofs/Rejection.lean`: the `rejection` and `rejection_bitset` walk modes in `crates/fn2v-core/src/walk.rs` (envelope `max(1, 1/q)`, the previous node's folded mass `w(v, t)·(1/p − envelope)⁺`, the `min(1, 1/q)` floor shortcut) sample exactly the node2vec and node2vec+ transition distribution.

Build (installs the toolchain in `lean-toolchain` through [elan](https://github.com/leanprover/elan)):

```
lake exe cache get
lake build
```

A clean build with no `sorry` means every theorem is proved.
