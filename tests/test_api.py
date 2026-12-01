"""Public API gate. Covers the surface that must keep working across the rewrite."""

import itertools
import subprocess
import sys

import numpy as np
import pytest

from fn2v import Graph, Node2Vec

EDGES = [("a", "b"), ("b", "c"), ("c", "a"), ("a", "d")]
WEIGHTED = [("a", "b", 1.0), ("b", "c", 2.0), ("c", "a", 3.0), ("a", "d", 4.0)]


def test_readme_unweighted():
    graph = Graph(EDGES, directed=False, weighted=False)
    n2v = Node2Vec(graph, dim=10, walk_length=100, window=10, p=2.0, q=0.5, workers=2)
    n2v.train(epochs=100)
    assert n2v.wv["a"].shape == (10,)
    assert np.isfinite(n2v.wv["a"]).all()


def test_readme_weighted():
    graph = Graph(WEIGHTED, directed=False, weighted=True)
    n2v = Node2Vec(graph, dim=10, walk_length=100, window=10, p=2.0, q=0.5, workers=2)
    n2v.train(epochs=10)
    assert n2v.wv["d"].shape == (10,)


@pytest.mark.parametrize("directed", [False, True])
def test_vectors_cover_all_nodes(directed):
    edges = [(i, (i * 7 + 3) % 50) for i in range(50)] + [(i, i + 1) for i in range(49)]
    graph = Graph(edges, directed=directed, weighted=False, verbose=False)
    n2v = Node2Vec(graph, dim=16, walk_length=20, window=5, workers=1)
    n2v.train(epochs=3, verbose=False)
    assert n2v.wv.vectors.shape == (50, 16)
    assert sorted(n2v.wv.index_to_key) == list(range(50))
    for node in range(50):
        assert n2v.wv[node].shape == (16,)


def test_train_reports_work():
    edges = [(i, (i + 1) % 30) for i in range(30)]
    graph = Graph(edges, directed=False, weighted=False, verbose=False)
    n2v = Node2Vec(graph, dim=8, walk_length=15, window=3, workers=2)
    work = n2v.train(epochs=4, verbose=False)
    assert work["walks"] == 4 * 30
    assert work["tokens"] == 4 * 30 * 15


def test_generate_random_walk_follows_edges():
    graph = Graph(EDGES, directed=False, weighted=False, verbose=False)
    n2v = Node2Vec(graph, dim=8, walk_length=12, window=3, p=0.5, q=2.0)
    adj = {frozenset(e) for e in EDGES}
    for start in range(4):
        walk = n2v.generate_random_walk(start)
        assert len(walk) == 12
        assert walk[0] == graph.node_names[start]
        assert all(frozenset(pair) in adj for pair in itertools.pairwise(walk))


def test_embeddings_separate_communities():
    a = [(i, j) for i in range(10) for j in range(i + 1, 10)]
    b = [(i + 10, j + 10) for i, j in a]
    graph = Graph(a + b + [(0, 10)], directed=False, weighted=False, verbose=False)
    n2v = Node2Vec(graph, dim=16, walk_length=40, window=5, workers=1)
    n2v.train(epochs=50, verbose=False)
    v = n2v.wv.vectors / np.linalg.norm(n2v.wv.vectors, axis=1, keepdims=True)
    order = [n2v.wv.key_to_index[k] for k in range(20)]
    sim = (v @ v.T)[np.ix_(order, order)]
    same = np.mean(
        [
            sim[i, j]
            for i in range(20)
            for j in range(20)
            if i != j and (i < 10) == (j < 10)
        ]
    )
    cross = np.mean(
        [sim[i, j] for i in range(20) for j in range(20) if (i < 10) != (j < 10)]
    )
    assert same > cross + 0.2


def test_cli(tmp_path):
    edges = tmp_path / "g.edg"
    edges.write_text("".join(f"{i} {(i + 1) % 20}\n" for i in range(20)))
    out = tmp_path / "g.out"
    cmd = [
        sys.executable,
        "-m",
        "fn2v.cli",
        str(edges),
        "--dim",
        "8",
        "--walk-length",
        "10",
        "--epochs",
        "2",
        "--output",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    assert out.exists() and out.stat().st_size > 0
