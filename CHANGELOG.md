# Changelog

Performance-related changes relative to fastnode2vec 0.0.7.

## Unreleased

### Per-thread copies of the hottest syn1neg rows

fastnode2vec (gensim) and fn2v both train Hogwild: every thread writes the shared syn1neg rows directly. On a skewed weighted graph a few nodes take most of the writes. On POS (edge weights from 0.5 to 1940, median 1) the 10 nodes with the highest weighted degree take 12.7% of negative draws and, since a weighted walk visits nodes in proportion to weighted degree, 33% of tokens. With 14 threads writing those rows, their cache lines bounce between cores. POS stopped scaling at 4 workers (train time 3.41 s on 1 thread, 1.21 s on 4, 1.26 s on 14), while grqc scaled 6.6x. Single-threaded, POS cost about the same per token as grqc (0.89 µs against 0.76 µs).

Now (`crates/fn2v-core/src/train.rs`) each thread keeps private copies of the 16 syn1neg rows with the highest weighted in-degree. `Buffers::draw` points targets at the copy, the kernel is unchanged, and after every walk the thread adds the rows it wrote back to the shared rows (`shared += local - base`) and reloads all 16. With one worker there are no copies, so seeded `workers=1` runs stay bit-identical (same embedding hashes on pos and grqc).

Flushing less often is faster but loses accuracy, because 14 threads each push stale deltas into the same row: once per chunk of 125 walks gave 0.50 s on POS but micro-F1 0.375 against 0.531 (grqc AUC 0.939 against 0.966), and every 8 walks cost 0.027 micro-F1. 64 rows instead of 16 was no faster on POS (0.68 s against 0.70 s) and ran about 0.0015 AUC lower on grqc.

Measured on an M4 Max, dim 128, 10 epochs, 14 workers, train only (`bench/kernel_bench.py`, median of 5, original and new builds interleaved in two rounds):

| case | before | after | change |
|---|---:|---:|---:|
| pos p=1 q=1 | 1.253 / 1.274 s | 0.695 / 0.714 s | −44% |
| pos p=0.25 q=4 | 1.506 s | 0.906 s | −40% |
| blogcatalog p=0.25 q=4 | 1.161 / 1.139 s | 1.116 / 1.125 s | −2.6% |
| grqc p=1 q=1 | 0.399 / 0.400 s | 0.394 / 0.415 s | within noise (spread 10-15%) |
| ppi p=0.25 q=4 | 0.435 / 0.444 s | 0.417 / 0.453 s | within noise (spread up to 11%) |

End to end against fastnode2vec (`bench/benchmark.py`, median of 3): pos p=1 q=1 1.38 s → 0.79 s (2.53x → 4.50x), pos p=0.25 q=4 1.63 s → 0.98 s (2.24x → 3.82x).

Quality (5 seeds, 14 workers), before → after: pos p=1 q=1 micro-F1 0.5310 ± 0.0045 → 0.5271 ± 0.0022, pos p=0.25 q=4 0.5158 ± 0.0067 → 0.5126 ± 0.0062, grqc AUC 0.9654-0.9666 over three baseline runs → 0.9650 / 0.9654, blogcatalog 0.3674 ± 0.0034 → 0.3662 ± 0.0037, ppi 0.2000 ± 0.0060 → 0.2009 ± 0.0048. All within one sd.

Tried and rejected: the same per-thread copies for the hottest syn0 (context) rows, flushed after every walk. Training diverged on POS: every row ended NaN in each of 3 seeds, with or without limiting copies to rows above 0.5% of walk visits. A hot context row takes about 50 updates per walk in each thread (6.6% of tokens, ~10 pairs each), and 14 deltas computed from the same base and added together overshoot. syn1neg rows tolerate per-walk flushing; syn0 rows do not.

### Target rows set up once per center (PLAN.md next step 2)

fastnode2vec (gensim's `fast_sentence_sg_neg`) computes each target row's address per (context, center) pair. fn2v did the same: for every pair it rebuilt the list of target row pointers, resized the dot-product output and recomputed the dot-group size with two divisions. Under shared negatives the targets are the same for every pair of a center's window.

Now `Buffers::draw` (`crates/fn2v-core/src/train.rs`) builds the row pointers, sizes the dot output and picks the group size once per draw, and each pair only runs the dot products and updates. Arithmetic is unchanged: a seeded `workers=1` run gives the same embedding hash.

Measured on an M4 Max, grqc p=q=1, dim 128, 10 epochs, train only (`bench/kernel_bench.py`). Counters from hyperfine 2 (`cpu_cycles`, `instructions`, median of 3, startup subtracted with an `--epochs 0` run), over 43.8 M pairs:

| build | cycles per pair | instructions per pair | wall, 1 thread (median of 5) |
|---|---:|---:|---:|
| before | 324.6 | 1477 | 3.474 s |
| after | 303.1 | 1361 | 3.269 s (−5.9%) |

With 14 workers (two interleaved rounds of 5, spreads up to 4.8% except one 13.8% round): grqc 0.426 / 0.422 s → 0.405 / 0.396 s (−5.6%), blogcatalog 1.164 / 1.176 s → 1.141 / 1.143 s (−2.4%), ppi 0.453 / 0.464 s → 0.442 / 0.440 s (−3.7%).

A dedicated path for the default draw of 6 distinct targets (two fixed 3-row dot groups on aarch64, 4 + 2 elsewhere, no `chunks`/`zip`/`match`) takes a further 45 instructions and 7 cycles per pair: 303.1 → 296.2 cycles, 1361 → 1316 instructions. Three interleaved rounds of 5, single-threaded: 3.268 / 3.311 / 3.296 s → 3.236 / 3.239 / 3.250 s (−1.5%). With 14 workers it is within noise (grqc 0.399 → 0.393 s, blogcatalog 1.132 → 1.119 s with one round the other way).

Tried and rejected, both with the same embedding hash: a branchless sigmoid (saturated ends stored in the table, index picked with selects), +27 instructions and +23 cycles per pair, 3.556 s; writing update steps into a pre-sized slice with a counter instead of `Vec::push`, −11 instructions but +17 cycles per pair, 3.426 s. The sigmoid and zero-gradient branches are well predicted, so turning them into data dependencies cost more than it saved.

### Rust 1.93.0 → 1.100.1 (no measurable change)

The extension is now built with rustc 1.100.1 instead of 1.93.0. Dependencies were already on their latest versions. A seeded `workers=1` run gives bit-identical vectors with both compilers.

Measured on an M4 Max, dim 128, 10 epochs, train only (`bench/kernel_bench.py`, median of 5, both builds from the same tree, two interleaved rounds each):

| case | threads | 1.93.0 | 1.100.1 |
|---|---:|---:|---:|
| grqc p=1 q=1 | 1 | 3.870 / 3.678 s | 3.879 / 3.526 s |
| grqc p=1 q=1 | 14 | 0.420 / 0.419 s | 0.448 / 0.421 s |
| blogcatalog p=0.25 q=4 | 14 | 1.158 / 1.175 s | 1.167 / 1.171 s |
| ppi p=0.25 q=4 | 14 | 0.452 / 0.459 s | 0.454 / 0.451 s |

Every difference is within the run-to-run spread.

### NEON kernels with fused multiply-adds (PLAN.md step 3)

fastnode2vec trains through gensim's BLAS `sdot`/`saxpy` calls. fn2v's fused kernel was portable Rust over `[f32; 16]` lanes, and the release binary held no `fmla` at all: Rust never contracts `a * b + c`, so every multiply-add was a separate `fmul.4s` and `fadd.4s`.

Now (`crates/fn2v-core/src/kernel.rs`):

- **NEON on aarch64.** `dots`, `update` and the in-order path for repeated negatives use `vfmaq_f32` / `vfmaq_n_f32` (60 `fmla.4s` in the built extension). It is selected with `cfg(target_arch = "aarch64")`, so it also runs on Linux aarch64. Every other target keeps the portable kernel unchanged. Both kernels are tested against a scalar reference on every aarch64 build.
- **Even dot groups on aarch64.** A pair's 6 rows are scored as 3 + 3 instead of 4 + 2, so neither pass has only 8 accumulator chains (−2.6% single-threaded). The portable kernel keeps 4 + 2: its 3-row pass runs at half speed, and 3 + 3 made it 2x slower overall.
- Fused multiply-adds round once instead of twice, so seeded runs differ from earlier builds in the last bits.

Measured on an M4 Max, dim 128, 10 epochs, train only (`bench/kernel_bench.py`, median of 5, original and new kernels built from the same tree and run interleaved, spread ≤ 2.3%):

| case | threads | before | after | change |
|---|---:|---:|---:|---:|
| grqc p=1 q=1 | 1 | 4.238 s | 3.481 s | −17.9% |
| grqc p=1 q=1 | 14 | 0.487 s | 0.420 s | −13.8% |
| blogcatalog p=0.25 q=4 | 14 | 1.344 s | 1.168 s | −13.1% |
| ppi p=0.25 q=4 | 14 | 0.518 s | 0.455 s | −12.2% |

Quality (5 seeds, 14 workers): grqc AUC 0.9651 ± 0.0009 (was 0.9653 ± 0.0021), blogcatalog micro-F1 0.3667 ± 0.0046 (was 0.3669 ± 0.0042).

Tried and rejected: const-generic widths (16-256) so the column loops fully unroll, +12% slower; two partial sums for the context row's update, +1.4% (and +50% when the sum was picked by a runtime index).

### Fused SGNS kernel, one queue over all epochs, padded rows (PLAN.md step 1)

gensim's `fast_sentence_sg_neg`, which fastnode2vec trains with, handles each (context, center) pair target by target: an `sdot`, then an `saxpy` into the `neu1e` buffer and an `saxpy` into the target row, and finally an `saxpy` of `neu1e` into the context row. Its job queue also runs each epoch to completion. fn2v's Rust trainer kept that per-target structure, and it started a fresh set of threads for every epoch, so each epoch ended with threads waiting for the slowest one.

Now (`crates/fn2v-core/src/train.rs`):

- **Fused kernel.** A pair's K+1 dot products share one pass over the context row, in groups of up to 4 target rows. A second pass applies every target row's update and the context row's update together, with no `neu1e` buffer. Values move through `[f32; 16]` locals, so LLVM emits plain vector loads, FMAs and stores with no runtime alias checks. When one draw of negatives holds the same row twice, that pair runs in gensim's order instead (each dot product sees the earlier targets' updates). That path costs under 1%, and keeps a seeded `workers=1` run bit-identical to the unfused kernel.
- **One queue over all epochs.** The epochs' shuffled start orders are concatenated (the same shuffle RNG stream as before) and threads take chunks from a single counter, so no thread waits at an epoch boundary. Chunks are guided: `remaining / (2 * threads)`, capped at `batch_walks`, so the last chunks are short and threads finish together. The learning rate is computed per walk from its position in the queue, instead of once per chunk, so seeded runs differ from earlier builds.
- **Padded rows.** `syn0` and `syn1neg` rows are padded with zeros to a multiple of 16 floats so the kernels need no scalar tail, and the matrices are page-aligned (`_padded_zeros` in `fn2v/node2vec.py`). `wv.vectors` is a `[:, :dim]` view of the padded array, non-contiguous only when dim is not a multiple of 16. `init_vectors` now fills a caller-allocated array and gives the same values as before. The plan asked for padding to 32 floats (whole 128-byte lines), but that measured no faster, even on com-youtube where the rows don't fit in cache: dim 100 padded to 112 or 128 was within 1%, and rows shifted 64 bytes off line alignment cost at most 1% wall time (0.2% cycles). So rows are padded only to 16 floats.

Measured on an M4 Max, grqc p=q=1, dim 128, 10 epochs, train only (hyperfine, 3 runs, σ ≤ 1%):

| build | threads | wall | cycles | instructions |
|---|---:|---:|---:|---:|
| previous kernel, one queue | 1 | 6.74 s | 27.8 G | 104.3 G |
| fused kernel, one queue | 1 | 4.27 s | 17.2 G | 90.4 G |

Instructions fell 13%, but IPC rose from 3.75 to 5.26, so cycles fell 38%. Paired runs of the whole training script with 14 threads (6 runs each, σ ≤ 1%):

| case | previous build | one queue | + fused kernel and padding |
|---|---:|---:|---:|
| grqc p=1 q=1 | 817 ms | 753 ms (−7.8%) | 540 ms (−34%) |
| blogcatalog p=0.25 q=4 | 2.04 s | 1.99 s (−2.7%) | 1.41 s (−31%) |

Thread count: 14 workers beat 10 (P-cores only) on every graph tested (whole script, 6-8 runs). grqc 241 → 219 ms, BlogCatalog 559 → 510 ms, PPI 242 → 232 ms, and com-youtube (1 epoch) 7.17 → 6.24 s. So `workers=-1` keeps using `os.cpu_count()`.

Quality (mean ± sd over 5 seeds, 14 threads, previous build → this one): grqc AUC 0.9654 ± 0.0008 → 0.9653 ± 0.0021, ppi 0.2003 ± 0.0070 → 0.2046 ± 0.0043, blogcatalog p=0.25 q=4 0.3688 ± 0.0023 → 0.3669 ± 0.0042, blogcatalog p=1 q=1 0.3769 ± 0.0028 → 0.3754 ± 0.0040, pos 0.5278 ± 0.0035 → 0.5315 ± 0.0056. All within one sd, and the accuracy floors pass.

A first version of the binding passed the RNG state width (16 words) to the kernels as the row width, so only the first 16 columns of each vector were trained. It looked 3x faster and lost 0.05 micro-F1 on BlogCatalog while grqc AUC rose. `tests/test_api.py::test_training_moves_every_dimension` now checks that training moves every column.

Benchmarks on an M4 Max (`bench/benchmark.py --runs 5`, dim 128, walk length 80, 10 walks per node, window 10, 14 workers; median wall time end to end, after this change):

| case | fastnode2vec | corvic-engine | fn2v | speedup vs fastnode2vec | accuracy (fastnode2vec / corvic-engine / fn2v) |
|---|---:|---:|---:|---:|---:|
| blogcatalog p=0.25 q=4 | 6.50 s | 4.81 s | 1.55 s | 4.21x | micro-F1 0.359 / 0.349 / 0.363 |
| blogcatalog p=1 q=1 | 6.11 s | 4.73 s | 1.48 s | 4.13x | micro-F1 0.366 / 0.354 / 0.371 |
| ppi p=0.25 q=4 | 2.88 s | 1.97 s | 0.64 s | 4.53x | micro-F1 0.206 / 0.196 / 0.195 |
| grqc p=1 q=1 | 3.00 s | 1.70 s | 0.57 s | 5.22x | AUC 0.963 / 0.955 / 0.964 |

Peak RSS is 43-124 MiB for fn2v, against 221-303 MiB for fastnode2vec. The single ppi micro-F1 (0.195) is one run. Over 5 seeds it is 0.2046 ± 0.0043, as above.

### Parallel edge-list parser, in-place `from_arrays`, mmap graph cache (PLAN.md step 4)

fastnode2vec read an edge list in Python (`row.split()` per line through a generator), interned names in a dict inside `Graph.__init__`, and built a scipy CSR. `build_graph(cache=True)` pickled the whole `Graph`. fn2v's first Rust core parsed in one thread with SipHash interning, inflated gzip with miniz_oxide, ran `Graph.from_arrays` through `np.unique` (a sort of every endpoint), and had no cache, because the Rust graph can't be pickled.

Now (`crates/fn2v-core/src/{io,intern,cache,par}.rs`):

- `Graph.from_file` maps plain files and inflates gzip with the `zlib-rs` backend of `flate2`. It splits the text at line breaks into one chunk per thread (when over 1 MB) and parses each with `memchr` and an `ahash` map. A sharded merge gives each name the id of its first sighting, ordered by (chunk, position in chunk), so node ids follow first appearance exactly as before. Errors still name the right line.
- `Graph.from_arrays` hands contiguous int32/int64/uint32/uint64 arrays (numpy, pandas Series, Arrow through `np.asarray`) to Rust without a copy. Ids within a range of 4x the edge count go through a dense lookup table, other ids through a hash map and a sort of the unique ids only. Names come out sorted and ids dense, as `np.unique` gave, so graphs are unchanged.
- `Graph.save` writes a versioned little-endian file (header, then the order, CSR, weights, alias tables and names, each 64-byte aligned), via a temporary file and a rename. `Graph.load` maps it. The CSR arrays are now `Buf<T>`, an owned `Vec` or a slice of the map behind a branch-free `Deref`, so walks and training read either one the same way. Loading checks offsets and ids (the trainer indexes rows through raw pointers), then builds the node names. `build_graph(cache=True)` and CLI `--cache` reuse `<file>.fn2v` while it is newer than the edge list and was built with the same `directed`/`weighted`.

Every bench graph, com-youtube (plain and gzip) and a random 60M-edge list give byte-identical names, `indptr`, `indices` and weights before and after, through both `from_file` and `from_arrays`. A seeded `workers=1` training run on grqc gives bit-identical embeddings.

Load times on an M4 Max (median of 3 alternating before/after rounds, each the median of 2-20 calls in one process, warm page cache; spread within ±10% except one slow 8.6 s round of the old parser):

| input | before | after |
|---|---:|---:|
| blogcatalog `from_file` (668k CSR entries) | 19.7 ms | 10.6 ms |
| com-youtube `from_file`, plain (6.0M) | 0.41 s | 0.15 s |
| com-youtube `from_file`, gzip | 0.51 s | 0.20 s |
| com-youtube `from_arrays`, int64 | 0.32 s | 0.069 s |
| random 30M-line list `from_file` (60M) | 7.5 s | 1.64 s |
| random 30M-line list `from_arrays`, int64 | 7.1 s | 0.88 s |
| com-youtube `Graph.load` | n/a | 0.043 s |
| random 30M-line list `Graph.load` | n/a | 0.10 s |

The single-threaded CSR build is now the largest part: 0.89 s of the 1.64 s on 60M entries, 0.076 s of 0.15 s on com-youtube. On the 60M-entry list the parser itself takes 0.74 s (about 600 MB/s), using 9 s of CPU across 14 threads against 7.5 s for the old single thread, the extra going to the merge.

Training is unaffected: blogcatalog p=0.25 q=4 with 14 workers, 5 alternating runs, median 2.05 s before and 2.08 s after (ranges 1.99-2.71 s and 2.01-2.64 s). Loading was about 1% of a benchmark run, so the end-to-end table does not move (`bench/benchmark.py --runs 5`, after this change):

| case | fastnode2vec | corvic-engine | fn2v | speedup vs fastnode2vec | accuracy (fastnode2vec / corvic-engine / fn2v) |
|---|---:|---:|---:|---:|---:|
| blogcatalog p=0.25 q=4 | 6.54 s | 4.80 s | 2.19 s | 2.99x | micro-F1 0.360 / 0.352 / 0.364 |
| blogcatalog p=1 q=1 | 6.77 s | 4.63 s | 2.18 s | 3.11x | micro-F1 0.363 / 0.357 / 0.380 |
| ppi p=0.25 q=4 | 2.93 s | 2.01 s | 0.94 s | 3.12x | micro-F1 0.210 / 0.200 / 0.203 |
| grqc p=1 q=1 | 3.01 s | 1.66 s | 0.85 s | 3.54x | AUC 0.960 / 0.958 / 0.965 |

### Initial vectors filled in Rust, in parallel (PLAN.md step 1)

fastnode2vec got its initial `syn0` from gensim's numpy-based init. fn2v's first version used one numpy `random((n, dim))` call followed by `(init - 0.5) / dim`, single-threaded and with two full-size temporaries.

Now `_core.init_vectors` fills the same distribution, (u - 0.5) / dim with u uniform in [0, 1), directly into the output array (`crates/fn2v-core/src/init.rs`). The matrix is cut into fixed blocks of 64K floats. Block i starts from the seed's xoshiro256++ state jumped i times (2^128 steps each), so the streams never overlap and the result is the same for any thread count. Each 64-bit draw gives two 24-bit floats. The array is allocated with calloc, so the filling threads also take the page faults in parallel. The seed is `SeedSequence((seed, 2**32))`, apart from the walk streams `(seed, 0..workers)`.

Median of 5 calls on an M4 Max, D=128, 14 threads:

| nodes | numpy | Rust | speedup |
|---:|---:|---:|---:|
| 100k | 38.1 ms | 4.2 ms | 9.1x |
| 1M | 745 ms | 42.0 ms | 17.7x |
| 5M | 3.68 s | 149 ms | 24.8x |

Peak memory for the init drops from about three copies of `syn0` to one. The benchmark graphs have at most 10k nodes, where init took under 1 ms before, so the end-to-end table does not move. A seeded run starts from different vectors than earlier builds, so its embeddings are not bit-identical to them.

### Shared negatives per window (PLAN.md step 3)

gensim's `fast_sentence_sg_neg`, which fastnode2vec trains with, draws K fresh negatives for every (context, center) pair. With window 10 that is about 11 pairs per center, so each center fetched about 55 random `syn1neg` rows.

Now the contexts in a center's window share one draw of K negatives (Ji et al. 2016). The window's pairs reuse K rows that stay in cache instead of fetching new random rows for each pair. Rows are still updated after every pair, as in gensim.

On grqc p=q=1 with 14 threads (paired hyperfine, 5 runs), instructions barely move (115 G → 105 G) but cycles drop from 63 G to 34 G: 1.49 s → 0.87 s. On BlogCatalog p=0.25 q=4: 167 G → 94 G cycles, 3.78 s → 2.21 s. The win is cache misses on random negative rows, not the write count. This corrects the step 1 profile, which blamed writes to shared rows.

Variants tried and dropped, all measured on grqc (AUC, mean of 5 seeds, sd ≤ 0.002, reference 0.9671):

- Summing each row's updates over the window and writing once (the pWord2Vec minibatch): 0.9625 AUC, and no faster (36 G cycles). Every context scores a shared negative before any has pushed it down, so the summed step overshoots.
- The same, but writing the positive row after every pair: 0.9622 AUC. The loss comes from the negatives.

Follow-up quality checks (5 seeds each, shared vs per-pair):

| case | shared | per pair |
|---|---:|---:|
| pos p=0.5 q=2 | 0.5322 ± 0.0020 | 0.5374 ± 0.0088 |
| blogcatalog p=1 q=1 | 0.3770 ± 0.0034 | 0.3759 ± 0.0034 |
| grqc, window 20 (AUC) | 0.9635 ± 0.0017 | 0.9663 ± 0.0013 |
| ppi, window 20 | 0.2022 ± 0.0068 | 0.1996 ± 0.0054 |
| blogcatalog p=0.25 q=4, window 20 | 0.3559 ± 0.0050 | 0.3568 ± 0.0017 |

The one clear loss is grqc at window 20 (−0.0028 AUC, about 2 sd; −0.0009 at window 10), where twice as many pairs share each draw. A new draw every 4 contexts recovered it (0.9674) but cost 8-24% wall time on grqc and BlogCatalog, and did not move POS (0.5296), whose gap is within its noise. The default stays one draw per window.

`Node2Vec(shared_negatives=False)` (CLI `--no-shared-negatives`) turns it off and draws per pair. That path consumes the RNG in the same order as before, so a seeded `workers=1` run reproduces the previous build bit for bit.

Quality of the kept version (mean ± sd over 5 seeds, reference = previous build): grqc AUC 0.9662 ± 0.0013 vs 0.9671 ± 0.0019, ppi micro-F1 0.2032 ± 0.0038 vs 0.2040 ± 0.0032, blogcatalog p=0.25 q=4 0.3681 ± 0.0025 vs 0.3675 ± 0.0028. All within one sd.

Benchmarks on an M4 Max (`bench/benchmark.py --runs 5`, same settings as below; median wall time end to end, after this change):

| case | fastnode2vec | corvic-engine | fn2v | speedup vs fastnode2vec | accuracy (fastnode2vec / corvic-engine / fn2v) |
|---|---:|---:|---:|---:|---:|
| blogcatalog p=0.25 q=4 | 6.55 s | 4.77 s | 2.24 s | 2.92x | micro-F1 0.364 / 0.344 / 0.372 |
| blogcatalog p=1 q=1 | 6.22 s | 4.72 s | 2.12 s | 2.93x | micro-F1 0.360 / 0.355 / 0.375 |
| ppi p=0.25 q=4 | 2.90 s | 1.98 s | 0.97 s | 3.00x | micro-F1 0.211 / 0.201 / 0.204 |
| grqc p=1 q=1 | 3.04 s | 1.66 s | 0.86 s | 3.54x | AUC 0.959 / 0.954 / 0.965 |

### Vectorized dot product, sigmoid table and zero-gradient skip (PLAN.md steps 1-2)

fastnode2vec trains with gensim's `fast_sentence_sg_neg`: BLAS `sdot`/`saxpy`, word2vec's 1000-entry sigmoid table, and it skips every pair whose dot product falls outside (-6, 6). fn2v's first Rust trainer wrote `dot` as a plain f32 sum, which LLVM may not reorder: it vectorized the products, then added the lanes into one register in a serial chain of `fadd`s, about 768 dependent adds per (context, center) pair. It also called `exp` for every sigmoid and never skipped.

Now (`crates/fn2v-core/src/train.rs`):

- `dot` keeps 16 partial sums, so LLVM emits independent vector FMAs on any target. Single-threaded grqc training went from 18.6 s to 11.0 s (1.70x), 14 threads from 2.36 s to 1.87 s.
- The sigmoid comes from word2vec's table, clamped to 0 and 1 outside (-6, 6). A pair is skipped only when its clamped gradient is zero: a positive scored above 6 or a negative scored below -6. word2vec's rule of skipping every saturated pair also drops negatives scored above 6, the largest corrections; with it, grqc AUC fell from 0.9661 to 0.9563 (mean of 5 seeds, sd ≤ 0.003). With the zero-gradient rule it is 0.9671. On grqc the skip removes 25% of instructions (152 G to 115 G) and takes the run from 2.46 s to 1.94 s; on BlogCatalog, where fewer dot products saturate, it saves 5% of instructions and about 1% of wall time.

Profile findings from the same work, all on grqc p=q=1 with 14 threads unless stated: every thread count executes the same instructions, but cycles grow from 46 G (1 thread) to 85 G (14 threads) at an unchanged clock. Giving each thread a private copy of `syn0`/`syn1neg` kept cycles at 48 G, so the remaining scaling loss is Hogwild threads writing the same embedding rows, mostly `syn1neg` rows hit by negatives. Threads are idle 4-12% of `train()`. gensim's cycles barely grow with threads, because its job queue keeps them only 61-68% busy.

Benchmarks on an M4 Max (`bench/benchmark.py --runs 5`, dim 128, walk length 80, 10 walks per node, window 10, 14 workers; median wall time end to end, after this change):

| case | fastnode2vec | corvic-engine | fn2v | speedup vs fastnode2vec | accuracy (fastnode2vec / corvic-engine / fn2v) |
|---|---:|---:|---:|---:|---:|
| blogcatalog p=0.25 q=4 | 8.70 s | 6.18 s | 5.32 s | 1.64x | micro-F1 0.367 / 0.350 / 0.361 |
| blogcatalog p=1 q=1 | 8.37 s | 6.03 s | 5.22 s | 1.61x | micro-F1 0.362 / 0.354 / 0.368 |
| ppi p=0.25 q=4 | 3.21 s | 2.28 s | 1.87 s | 1.72x | micro-F1 0.211 / 0.198 / 0.202 |
| grqc p=1 q=1 | 3.48 s | 2.10 s | 1.97 s | 1.76x | AUC 0.957 / 0.957 / 0.968 |

The laptop ran slower during this session than for the earlier entries (blogcatalog took 3.9 s for fn2v an hour before this run), so compare rows within this table, not across entries. The before/after figures above come from paired hyperfine runs of the two builds.

### Negatives drawn by degree^0.75, `ns_exponent` (PLAN.md step 4)

fastnode2vec built gensim's vocabulary with each node counted once. gensim draws negatives by `count ** ns_exponent`, so with every count equal to 1 the draw was uniform whatever the exponent. fn2v's first Rust trainer kept that uniform draw.

Now `Node2Vec(ns_exponent=0.75)` (CLI `--ns-exponent`) draws negatives in proportion to weighted in-degree ** `ns_exponent`, using a Vose alias table over all nodes built once per `train()` call. On an undirected graph, weighted degree is the walk's stationary visit rate, so this is the graph form of the reference node2vec's word2vec `count ** 0.75`. `ns_exponent=0.0` keeps the old single `rng.below(n)` draw, so it reproduces the previous behavior and RNG stream exactly.

Quality on an M4 Max (dim 128, walk length 80, 10 walks per node, window 10, 5 negatives, all cores, mean ± sd over 5 unseeded runs; micro-F1, AUC for ca-GrQc):

| case | uniform (`0.0`) | `0.75` |
|---|---:|---:|
| blogcatalog p=1 q=1 | 0.3530 ± 0.0016 | 0.3746 ± 0.0007 |
| blogcatalog p=0.25 q=4 | 0.3564 ± 0.0024 | 0.3658 ± 0.0038 |
| ppi p=0.25 q=4 | 0.2051 ± 0.0061 | 0.2043 ± 0.0032 |
| grqc p=1 q=1 (AUC) | 0.9675 ± 0.0008 | 0.9662 ± 0.0015 |
| pos p=0.5 q=2 | 0.4652 ± 0.0032 | 0.5335 ± 0.0028 |

Training time on blogcatalog p=q=1, 6 interleaved runs each: 3.55 s → 3.81 s median (+7%). The alias draw costs a second RNG call and a random read from the n-sized table.

### Rust core, no gensim or numba (PLAN.md phase 1)

fastnode2vec builds a scipy CSR in Python, samples walks in numba (`searchsorted` over cumulative weights for weighted graphs, rejection sampling with a binary search for p, q ≠ 1), converts every walk back to node names, and trains with gensim's `Word2Vec`, which hashes the names back to ints and runs a Cython skip-gram behind a Python job queue.

Now the package depends on numpy and click only. A Rust extension (`crates/fn2v-core`, built with maturin as `fn2v._core`) does the rest:

- CSR built by counting sort from u32 id arrays, with u64 `indptr`, rows sorted, duplicate edges merged by summing weights (scipy's behavior). Nodes are renumbered by descending degree. `Graph.from_arrays` and `Graph.from_file` (plain or gzip edge lists, parsed in Rust) skip the Python tuple loop.
- Alias tables for weighted first-order steps: O(1) instead of O(log d).
- The walk mode is picked automatically per (graph, p, q): first order when p = q = 1; precomputed 2nd-order alias tables when they fit in 32M entries (256 MB), built in parallel, O(1) per step with no rejection; otherwise rejection sampling with a sorted-row membership test (linear scan up to degree 16, binary search above), or a global adjacency bitset on dense graphs whose n² bits fit in 16 MB.
- node2vec+ (`extend=True`, `gamma`), with PecanPy's rules.
- Walks and training are fused: each thread takes chunks of start nodes from an atomic counter, walks into a reused buffer and trains on it at once, with the GIL released for the whole `train()`. No walk lists, no names, no job queue. The trainer is plain scalar Hogwild SGNS with uniform negatives, the same update as gensim's `fast_sentence_sg_neg`, except saturated dot products are not skipped.
- The xoshiro256++ generator moved to Rust, still seeded from Python with `SeedSequence((seed, stream))`.

Benchmarks on an M4 Max (`bench/benchmark.py --impls fn2v,fastnode2vec --runs 3`, dim 128, walk length 80, 10 walks per node, window 10, all cores; median wall time end to end):

| case | fastnode2vec | fn2v | speedup | peak RSS (fastnode2vec → fn2v) | accuracy (fastnode2vec → fn2v) |
|---|---:|---:|---:|---:|---:|
| blogcatalog p=0.25 q=4 | 9.79 s (±0.49) | 7.80 s (±0.12) | 1.25x | 304 → 137 MiB | micro-F1 0.358 → 0.349 |
| blogcatalog p=1 q=1 | 8.90 s (±0.40) | 9.09 s (±1.62) | 0.98x | 310 → 128 MiB | micro-F1 0.356 → 0.358 |
| ppi p=0.25 q=4 | 3.52 s (±0.34) | 3.05 s (±0.53) | 1.15x | 224 → 95 MiB | micro-F1 0.201 → 0.210 |
| grqc p=1 q=1 | 3.02 s (±0.28) | 3.70 s (±0.07) | 0.82x | 221 → 46 MiB | AUC 0.957 → 0.969 |

A cargo build overlapped the blogcatalog p=1 q=1 runs, so that row is noisy. CPU time stays close to gensim's (about 60 s on BlogCatalog for both), so the scalar trainer is the limit now; the wall-time wins come from walks and removing the Python round trips, and grqc is slower, probably because training dominates on a graph that small (not profiled). Phase 2's NEON and shared-negatives kernels target that. Peak memory drops 2-5x. The accuracy floors in `tests/test_accuracy.py` pass on all five datasets.

### Per-thread xoshiro256++ RNG for walks (PLAN.md idea 6)

The numba kernels below were replaced by the Rust core above; the generator and seeding scheme carried over.

fastnode2vec draws walk randomness from numba's `np.random` (Mersenne Twister, hidden per-thread state): `np.random.choice` for uniform neighbors and `np.random.rand` for weighted neighbors and rejection trials. With a seed it also calls `np.random.seed(seed)` at the start of every training batch, so every batch replays the same random stream.

Now (`fn2v/rng.py`):

- xoshiro256++ with an explicit state array, passed into the numba walk kernels. Each thread gets its own state, padded to a 128-byte cache line. There is no shared state.
- Uniform neighbors use Lemire's nearly divisionless bounded integer instead of `np.random.choice`. Floats are `(x >> 11) · 2⁻⁵³`.
- States are seeded through `np.random.SeedSequence`: from OS entropy by default, or from `(seed, stream)` when `Node2Vec(seed=...)` is set. Streams are numbered in the order threads first draw, starting at 0 on each `train()` call. A seeded run with `workers=1` is reproducible, and batches no longer replay the same stream.
- `Graph.generate_random_walk` takes an optional keyword `rng_state` (from `fn2v.rng.new_state`). Without it, the calling thread's default state is used.

Benchmarks on an M4 Max, BlogCatalog, walk length 80.

Walk kernel alone, single thread, 30,936 walks called from a numba loop (best of 5):

| p, q | before | after | speedup |
|---|---:|---:|---:|
| 1, 1 | 20.0 ns/step | 13.7 ns/step | 1.46x |
| 0.25, 4 | 319 ns/step | 212 ns/step | 1.51x |

End to end (`bench/benchmark.py --impls fn2v --runs 3`, median wall time) shows no clear change. Walks take about 2 s of the ~65 s of CPU time; gensim training and per-walk Python calls take the rest.

| case | before | after |
|---|---:|---:|
| blogcatalog p=1 q=1 | 10.73 s (±2.21) | 6.41 s (±0.04) |
| blogcatalog p=0.25 q=4 | 6.80 s | 6.62 s |
| ppi p=0.25 q=4 | 2.91 s | 3.04 s |
| grqc p=1 q=1 | 3.07 s | 3.20 s |

The blogcatalog p=1 q=1 baseline was too noisy (±2.2 s) to support any speedup claim. Accuracy stayed within run-to-run variation (micro-F1 0.361→0.362 and 0.360→0.356 on BlogCatalog, 0.210→0.202 on PPI, AUC 0.960→0.957 on GrQc). The test suite passes, including the chi-square walk-distribution tests and the accuracy floors.
