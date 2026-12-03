import gzip
import os
import random

import numpy as np
import pytest

from fn2v import Graph, Node2Vec
from fn2v.build_graph import build_graph
from fn2v.rng import new_state


def csr(graph):
    weights = None if graph.weights is None else graph.weights.tolist()
    return (
        graph.node_names.tolist(),
        graph.indptr.tolist(),
        graph.indices.tolist(),
        weights,
    )


@pytest.fixture(scope="module")
def big_edges():
    # Over 1 MB of text, so the parser splits it across threads.
    rng = random.Random(0)
    names = [f"n{rng.randrange(10**9)}" for _ in range(20_000)]
    return [
        (rng.choice(names), rng.choice(names), round(rng.uniform(0.5, 3), 3))
        for _ in range(120_000)
    ]


@pytest.mark.parametrize("weighted", [False, True])
def test_parallel_parse_matches_tuples(tmp_path, big_edges, weighted):
    rows = big_edges if weighted else [e[:2] for e in big_edges]
    text = "".join(" ".join(map(str, r)) + "\n" for r in rows)
    assert len(text) > 2 << 20
    plain, packed = tmp_path / "g.edg", tmp_path / "g.edg.gz"
    plain.write_text(text)
    with gzip.open(packed, "wt") as f:
        f.write(text)
    expected = csr(Graph(rows, directed=False, weighted=weighted))
    assert csr(Graph.from_file(plain, weighted=weighted)) == expected
    assert csr(Graph.from_file(packed, weighted=weighted)) == expected


def test_parse_error_reports_line_in_later_chunk(tmp_path):
    lines = ["a b\n"] * 600_000 + ["c\n"] + ["d e\n"] * 10
    path = tmp_path / "g.edg"
    path.write_text("".join(lines))
    with pytest.raises(OSError, match="line 600001: expected 2 columns, got 1"):
        Graph.from_file(path)


def test_empty_file(tmp_path):
    path = tmp_path / "g.edg"
    path.write_text("")
    assert len(Graph.from_file(path).node_names) == 0


@pytest.mark.parametrize(
    "dtype", [np.int8, np.int32, np.int64, np.uint32, np.uint64, np.float64]
)
def test_from_arrays_dtypes_match_unique(dtype):
    rng = np.random.default_rng(0)
    src = rng.integers(0, 100, 500).astype(dtype)
    dst = rng.integers(0, 100, 500).astype(dtype)
    graph = Graph.from_arrays(src, dst)
    names, inverse = np.unique(np.concatenate([src, dst]), return_inverse=True)
    reference = Graph.__new__(Graph)
    reference._init(names, inverse[:500], inverse[500:], None, False)
    assert csr(graph) == csr(reference)
    assert graph.node_names.dtype == names.dtype


def test_from_arrays_sparse_ids():
    src = np.array([2**62, -(2**62), 5, 2**62])
    dst = np.array([5, 7, -(2**62), 7])
    graph = Graph.from_arrays(src, dst)
    assert sorted(graph.node_names.tolist()) == [-(2**62), 5, 7, 2**62]
    assert len(graph.indices) == 8


def test_from_arrays_reads_ids_in_place(monkeypatch):
    from fn2v import _core

    seen = []
    intern_ids = _core.intern_ids
    monkeypatch.setattr(
        _core, "intern_ids", lambda s, d: seen.append((s, d)) or intern_ids(s, d)
    )
    src, dst = np.arange(10), np.arange(1, 11)
    Graph.from_arrays(src, dst)
    assert seen[0][0] is src and seen[0][1] is dst


GRAPHS = {
    "str": lambda: Graph(
        [("a", "b"), ("b", "c"), ("c", "a"), ("a", "dé")], False, False
    ),
    "int": lambda: Graph([(1, 2), (2, 3), (3, 1), (1, -4)], True, False),
    "array": lambda: Graph.from_arrays(np.array([10, 20, 30]), np.array([20, 30, 40])),
    "weighted": lambda: Graph(
        [("a", "b", 1.0), ("b", "c", 2.5), ("c", "a", 3.0)], False, True
    ),
}


@pytest.mark.parametrize("kind", GRAPHS)
def test_save_load_round_trip(tmp_path, kind):
    graph = GRAPHS[kind]()
    path = tmp_path / "g.fn2v"
    graph.save(path)
    loaded = Graph.load(path)
    assert csr(loaded) == csr(graph)
    assert (loaded.directed, loaded.weighted) == (graph.directed, graph.weighted)
    for start in range(len(graph.node_names)):
        a, b = new_state(1), new_state(1)
        assert graph.generate_random_walk(
            8, 0.5, 2.0, start, rng_state=a
        ) == loaded.generate_random_walk(8, 0.5, 2.0, start, rng_state=b)


def test_loaded_graph_trains(tmp_path):
    path = tmp_path / "g.fn2v"
    GRAPHS["weighted"]().save(path)
    n2v = Node2Vec(Graph.load(path), dim=8, walk_length=10, window=3)
    n2v.train(epochs=2, verbose=False)
    assert np.isfinite(n2v.wv["a"]).all()


def test_save_rejects_mixed_names(tmp_path):
    graph = Graph([("a", 1)], directed=False, weighted=False)
    with pytest.raises(TypeError, match="all str or all int64"):
        graph.save(tmp_path / "g.fn2v")


def test_load_rejects_bad_files(tmp_path):
    path = tmp_path / "g.fn2v"
    path.write_bytes(b"not a graph")
    with pytest.raises(ValueError, match="not an fn2v graph cache"):
        Graph.load(path)
    GRAPHS["str"]().save(path)
    data = bytearray(path.read_bytes())
    data[8] = 99
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="version 99"):
        Graph.load(path)
    path.write_bytes(path.read_bytes()[:100])
    with pytest.raises(ValueError):
        Graph.load(path)


def test_build_graph_cache(tmp_path):
    source = tmp_path / "g.edg"
    source.write_text("a b\nb c\n")
    cached = tmp_path / "g.edg.fn2v"
    first = build_graph(source, False, False, cache=True)
    assert cached.exists()
    stamp = cached.stat().st_mtime_ns
    assert csr(build_graph(source, False, False, cache=True)) == csr(first)
    assert cached.stat().st_mtime_ns == stamp

    assert build_graph(source, True, False, cache=True).directed
    source.write_text("a b\nb c\nc d\n")
    os.utime(source, ns=(cached.stat().st_mtime_ns + 10**9,) * 2)
    assert "d" in build_graph(source, True, False, cache=True).node_names.tolist()
