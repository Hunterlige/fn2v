[![DOI](https://zenodo.org/badge/257390910.svg)](https://zenodo.org/badge/latestdoi/257390910)


# fn2v

*Really* fast implementation of node2vec with a Rust core. Walks are generated and trained on in the same threads, without the GIL, and the only runtime dependency is numpy. Memory usage is **linear** and scales with your data unlike most other implementations. The sampling algorithm is described in this [blog post](https://louisabraham.github.io/articles/node2vec-sampling.html).

## API

```python
from fn2v import Graph, Node2Vec

graph = Graph(
    [("a", "b"), ("b", "c"), ("c", "a"), ("a", "d")], directed=False, weighted=False
)

# or
graph = Graph(
    [("a", "b", 1), ("b", "c", 2), ("c", "a", 3), ("a", "d", 4)],
    directed=False,
    weighted=True,
)

n2v = Node2Vec(graph, dim=10, walk_length=100, window=10, p=2.0, q=0.5, workers=2)

n2v.train(epochs=100)

print(n2v.wv["a"])
```

Graphs can also be built from arrays or read from an edge list (gzip if the name ends in `.gz`):

```python
graph = Graph.from_arrays(src, dst, weight=None, directed=False)
graph = Graph.from_file("edges.txt", directed=False, weighted=False)
```

`from_arrays` takes numpy arrays, pandas Series or Arrow arrays. Contiguous `int32`, `int64`, `uint32` or `uint64` ids are read in place, without a copy; other dtypes go through `np.unique`. Either way `node_names` holds the unique ids in sorted order. `from_file` splits the file across threads and names nodes by first appearance.

A built graph can be saved to a binary file and loaded back without parsing or rebuilding. `Graph.load` memory-maps the file, so loading costs little more than creating the node names:

```python
graph.save("edges.fn2v")
graph = Graph.load("edges.fn2v")
```

Node names must be all strings or all 64-bit integers (they load back as an `int64` array). The file starts with a format version, and `Graph.load` raises `ValueError` for a file from another version. `build_graph(filename, directed, weighted, cache=True)` and the CLI's `--cache` keep the graph in `<filename>.fn2v` and rebuild it when the edge list is newer or `directed`/`weighted` differ.

`Node2Vec` also takes `negative`, `ns_exponent` and `shared_negatives` (see below), `alpha`, `min_alpha`, and `extend=True` for [node2vec+](https://doi.org/10.1093/bioinformatics/btad047) on weighted graphs. The walk strategy (first order, precomputed 2nd-order alias tables, or rejection sampling) is chosen automatically from `p`, `q` and the graph's size.

### Negative sampling

`ns_exponent` (default `0.75`) sets how training picks negative samples, the random nodes each (node, context) pair is pushed away from. A node is drawn with probability proportional to its weighted in-degree raised to `ns_exponent`:

```python
Node2Vec(graph, dim=10, walk_length=100, window=10, ns_exponent=0.75)  # default
Node2Vec(
    graph, dim=10, walk_length=100, window=10, ns_exponent=0.0
)  # uniform, like fastnode2vec
```

The reference node2vec trains word2vec on its walks, and word2vec draws negatives by `count ** 0.75`, where `count` is how often a node appears in the walks. fn2v uses the weighted in-degree in place of that count, because it can be computed before any walk runs. On an undirected graph, a random walk visits each node in proportion to its weighted degree, so the two match. With `p` or `q` far from 1 the visit counts can drift from degree. A node that no edge points to is never drawn as a negative unless `ns_exponent=0`. fastnode2vec counted every node once, so its gensim sampling was uniform no matter the exponent. Pass `ns_exponent=0.0` to reproduce its behavior. The CLI takes `--ns-exponent`.

`shared_negatives` (default `True`) makes all the contexts in a node's window share one draw of negatives instead of drawing new ones for every (node, context) pair. The window then reuses a few rows that stay in cache, which makes training about 1.7x faster, with accuracy within noise on the benchmark graphs. `shared_negatives=False` draws per pair, as fastnode2vec did. The CLI takes `--no-shared-negatives`.

`n2v.wv` is a small `KeyedVectors` class: `wv[key]`, `wv.vectors`, `wv.index_to_key`, `wv.key_to_index`, `wv.most_similar(key)`, `wv.save(path)`, `KeyedVectors.load(path)` and `wv.save_word2vec_format(path)`.

Changes from fastnode2vec: `Node2Vec` is no longer a subclass of gensim's `Word2Vec`, so gensim-only methods and keyword arguments are gone (unknown keywords raise `TypeError`). Only skip-gram with negative sampling is implemented. Negatives follow degree^0.75 by default instead of fastnode2vec's uniform draw (`ns_exponent=0.0` restores it), and are shared across each window (`shared_negatives=False` restores a draw per pair). Nodes are renumbered by descending degree, so `graph.node_names` and `wv.index_to_key` are in that order.

## CLI


```
Usage: fn2v [OPTIONS] FILENAME

Options:
  --directed
  --weighted
  --cache                  Reuse the graph from FILENAME.fn2v, writing it if
                           stale.
  --dim INTEGER            [required]
  --p FLOAT
  --q FLOAT
  --walk-length INTEGER    [required]
  --context INTEGER
  --epochs INTEGER         [required]
  --workers INTEGER
  --batch-walks INTEGER
  --ns-exponent FLOAT
  --shared-negatives / --no-shared-negatives
  --output PATH
  --format [npz|word2vec]
  --help                   Show this message and exit.

```


Compute embeddings of the [Gnutella peer-to-peer network](https://snap.stanford.edu/data/p2p-Gnutella08.html):

```
wget https://snap.stanford.edu/data/p2p-Gnutella08.txt.gz
fn2v p2p-Gnutella08.txt.gz --dim 16 --walk-length 100 --epochs 10 --workers 2
```

## Load embeddings produced by the CLI

```python
from fn2v import KeyedVectors

wv = KeyedVectors.load("p2p-Gnutella08.txt.gz.wv")
```

With `--format word2vec`, gensim can read the file through `KeyedVectors.load_word2vec_format`.

## Building from source

Building needs a Rust toolchain. `uv sync` builds the extension with [maturin](https://www.maturin.rs/) and rebuilds it when files under `crates/` change.

