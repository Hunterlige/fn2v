# Benchmark

One benchmark compares the speed and accuracy of node2vec implementations. hyperfine 2 times each run end to end, from process start to embeddings on disk.

```bash
uv run bench/benchmark.py                  # both implementations, default cases
uv run bench/benchmark.py --impls fn2v     # only this repo
uv run bench/benchmark.py --cases ppi:0.25:4 grqc:1:1 --runs 5
```

Implementations: `fn2v` (this repo, root project env) and `fastnode2vec` (PyPI 0.0.7). The baseline is its own uv project under `impls/`, so its pins stay apart from the root project. The benchmark runs `uv sync` on each before timing.

Default cases are `blogcatalog:1:1`, `blogcatalog:0.25:4`, `ppi:0.25:4` and `grqc:1:1` (dataset:p:q), with dim 128, walk length 80, 10 walks per node, window 10, 5 negatives, and all cores. Datasets download on first use into `data/` and are checked against `dataset_hashes.json`.

Results go to `out/`. There is one hyperfine JSON and Markdown file per case, plus `summary.md` and `summary.json`, which hold median wall time, speedup versus fastnode2vec, CPU time, peak memory, and accuracy (micro-F1 for classification datasets, link-prediction AUC for grqc).

## Tests

```bash
uv run pytest                 # everything, about 35 s
uv run pytest -m "not slow"   # skip the accuracy tests on real graphs
```

- `tests/test_api.py` covers the public API and the CLI.
- `tests/test_walks.py` does a chi-square test of sampled transitions against the exact node2vec probabilities.
- `tests/test_accuracy.py` checks embedding accuracy against floors measured on fastnode2vec 0.0.7.
