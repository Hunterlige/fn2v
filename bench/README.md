# Benchmark

One benchmark compares the speed and accuracy of node2vec implementations. hyperfine 2 times each run end to end, from process start to embeddings on disk.

```bash
uv run bench/benchmark.py                  # all implementations, default cases
uv run bench/benchmark.py --impls fn2v     # only this repo
uv run bench/benchmark.py --cases ppi:0.25:4 grqc:1:1 --runs 5
uv run bench/benchmark.py --impls fn2v,fastnode2vec,node2vec --cases grqc:1:1
```

Implementations: `fn2v` (this repo), `fastnode2vec` (PyPI 0.0.7) and `corvic-engine` (the node2vec in `corvic_engine.embed`, built from a corvic-engine checkout at `../corvic-engine`). Each is its own uv project under `impls/`, so their pins stay apart from the root project. The benchmark runs `uv sync` on each before timing and rebuilds `fn2v` and `corvic-engine` from source; the first corvic-engine build compiles its Rust extension and takes a few minutes. Skip it with `--exclude corvic-engine`.

`node2vec` (PyPI 0.5.0, the networkx + gensim reference) is opt-in: it is not in the default set, so name it in `--impls`. It precomputes every transition probability in Python, which is slow and memory-hungry on the larger graphs. Its project overrides the package's `numpy<2` pin, which has no Python 3.13 wheels. To train the same amount as the others, it runs gensim for one epoch over `walks-per-node` walks per node with `min_count=1`.

corvic-engine has no edge weights, so it sits out weighted datasets (`pos`), and it ignores `--seed`.

Default cases are `blogcatalog:1:1`, `blogcatalog:0.25:4`, `ppi:0.25:4` and `grqc:1:1` (dataset:p:q), with dim 128, walk length 80, 10 walks per node, window 10, 5 negatives, and all cores. Datasets download on first use into `data/` and are checked against `dataset_hashes.json`.

Results go to `out/`. There is one hyperfine JSON and Markdown file per case, plus `summary.md` and `summary.json`, which hold median wall time, speedup versus fastnode2vec, CPU time, peak memory, and accuracy (micro-F1 for classification datasets, link-prediction AUC for grqc).

The chart in the top-level README is drawn from `summary.json` by `plot.py`, which writes `assets/benchmark-light.svg` and `assets/benchmark-dark.svg`:

```bash
uv run bench/benchmark.py --impls fn2v,fastnode2vec,node2vec,torch-geometric,mlx-graphs --cases ppi:1:1
uv run bench/plot.py --case ppi-p1-q1
```

## Tests

```bash
uv run pytest                 # everything, about 35 s
uv run pytest -m "not slow"   # skip the accuracy tests on real graphs
```

- `tests/test_api.py` covers the public API and the CLI.
- `tests/test_walks.py` does a chi-square test of sampled transitions against the exact node2vec probabilities.
- `tests/test_accuracy.py` checks embedding accuracy against floors measured on fastnode2vec 0.0.7.
