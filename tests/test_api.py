"""Public API gate. Covers the surface that must keep working across the rewrite."""

import gzip
import itertools
import subprocess
import sys

import numpy as np
import pytest

from fn2v import Graph, KeyedVectors, Node2Vec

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


@pytest.mark.parametrize("shared_negatives", [True, False])
def test_embeddings_separate_communities(shared_negatives):
    a = [(i, j) for i in range(10) for j in range(i + 1, 10)]
    b = [(i + 10, j + 10) for i, j in a]
    graph = Graph(a + b + [(0, 10)], directed=False, weighted=False, verbose=False)
    n2v = Node2Vec(
        graph,
        dim=16,
        walk_length=40,
        window=5,
        workers=1,
        shared_negatives=shared_negatives,
    )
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
        "--no-shared-negatives",
        "--output",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    assert out.exists() and out.stat().st_size > 0


def named_edges(graph):
    names = [int(x) for x in graph.node_names]
    return {
        (names[a], names[b])
        for a in range(len(names))
        for b in graph.indices[graph.indptr[a] : graph.indptr[a + 1]]
    }


def test_from_arrays_and_from_file_match_tuples(tmp_path):
    edges = [(i, (i * 7 + 3) % 40) for i in range(40)] + [(i, i + 1) for i in range(39)]
    path = tmp_path / "g.edg.gz"
    with gzip.open(path, "wt") as f:
        f.write("# comment\n" + "".join(f"{a} {b}\n" for a, b in edges))
    src, dst = np.array(edges).T
    expected = named_edges(Graph(edges, directed=False, weighted=False))
    assert expected == {e for a, b in edges for e in [(a, b), (b, a)]}
    assert named_edges(Graph.from_arrays(src, dst)) == expected
    assert named_edges(Graph.from_file(path)) == expected


def test_from_file_rejects_bad_rows(tmp_path):
    path = tmp_path / "g.edg"
    path.write_text("a b\nc\n")
    with pytest.raises(OSError, match="line 2"):
        Graph.from_file(path)


def test_weighted_graph_rejects_non_positive_weights():
    with pytest.raises(ValueError, match="positive"):
        Graph([("a", "b", 0.0)], directed=False, weighted=True)


def test_node2vec_plus_trains():
    graph = Graph(WEIGHTED, directed=False, weighted=True, verbose=False)
    n2v = Node2Vec(graph, dim=8, walk_length=20, window=3, p=0.5, q=2.0, extend=True)
    assert n2v.train(epochs=5, verbose=False)["walks"] == 5 * 4


def test_invalid_arguments():
    graph = Graph(EDGES, directed=False, weighted=False, verbose=False)
    with pytest.raises(TypeError):
        Node2Vec(graph, dim=8, walk_length=10, window=3, hs=1)
    with pytest.raises(NotImplementedError):
        Node2Vec(graph, dim=8, walk_length=10, window=3, use_skipgram=False)
    with pytest.raises(ValueError):
        Node2Vec(graph, dim=8, walk_length=10, window=3, p=0.0)
    with pytest.raises(ValueError):
        Node2Vec(graph, dim=8, walk_length=10, window=3, ns_exponent=float("nan"))


def test_shared_negatives_flag_changes_training():
    graph = Graph(EDGES, directed=False, weighted=False, verbose=False)

    def vectors(shared):
        n2v = Node2Vec(
            graph, dim=8, walk_length=10, window=3, seed=1, shared_negatives=shared
        )
        n2v.train(epochs=3, verbose=False)
        return n2v.wv.vectors

    np.testing.assert_array_equal(vectors(False), vectors(False))
    assert not np.array_equal(vectors(True), vectors(False))


def test_keyed_vectors_round_trip(tmp_path):
    graph = Graph(EDGES, directed=False, weighted=False, verbose=False)
    n2v = Node2Vec(graph, dim=8, walk_length=10, window=3)
    n2v.train(epochs=2, verbose=False)
    path = tmp_path / "emb.wv"
    n2v.wv.save(path)
    loaded = KeyedVectors.load(path)
    assert loaded.index_to_key == n2v.wv.index_to_key
    np.testing.assert_array_equal(loaded.vectors, n2v.wv.vectors)
    assert [k for k, _ in n2v.wv.most_similar("a", topn=3)] != []
    assert "a" in loaded and "z" not in loaded


@pytest.mark.parametrize("dim", [16, 40, 128])
def test_training_moves_every_dimension(dim):
    edges = [(i, (i * 7 + 3) % 50) for i in range(50)] + [(i, i + 1) for i in range(49)]
    graph = Graph(edges, directed=False, weighted=False, verbose=False)
    n2v = Node2Vec(graph, dim=dim, walk_length=20, window=5, workers=2, seed=0)
    before = n2v.wv.vectors.copy()
    n2v.train(epochs=3, verbose=False)
    assert (np.abs(n2v.wv.vectors - before).max(axis=0) > 1e-4).all()
    assert (np.abs(n2v.syn1neg).max(axis=0) > 1e-4).all()
    assert n2v.wv.vectors.shape == (50, dim)
