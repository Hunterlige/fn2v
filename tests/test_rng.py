import threading

import numpy as np
import pytest
from scipy.stats import chisquare

from fn2v import Graph, Node2Vec, _core
from fn2v.rng import ThreadRng, new_state

MASK = (1 << 64) - 1


def reference_xoshiro256pp(s, n):
    s = list(s)
    rotl = lambda x, k: ((x << k) | (x >> (64 - k))) & MASK
    out = []
    for _ in range(n):
        out.append((rotl((s[0] + s[3]) & MASK, 23) + s[0]) & MASK)
        t = (s[1] << 17) & MASK
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = rotl(s[3], 45)
    return out


def test_xoshiro_matches_reference():
    state = new_state(0)
    seed = [int(x) for x in state[:4]]
    got = [int(x) for x in _core._rng_u64(state, 1000)]
    assert got == reference_xoshiro256pp(seed, 1000)

    state[:4] = [1, 2, 3, 4]
    assert int(_core._rng_u64(state, 1)[0]) == 41943041


@pytest.mark.parametrize("n", [1, 3, 7, 1000, 2**31 + 11])
def test_next_below_is_in_range_and_uniform(n):
    state = new_state(1)
    draws = _core._rng_below(state, n, 50_000).astype(np.int64)
    assert draws.min() >= 0 and draws.max() < n
    if 1 < n <= 1000:
        counts = np.bincount(draws, minlength=n)
        assert chisquare(counts).pvalue > 1e-6


def test_next_float_is_in_unit_interval():
    state = new_state(2)
    draws = _core._rng_f64(state, 50_000)
    assert draws.min() >= 0.0 and draws.max() < 1.0
    assert abs(draws.mean() - 0.5) < 0.01


def test_threads_get_distinct_streams():
    rng = ThreadRng(seed=5)
    states = []

    def grab():
        states.append(rng.state())

    threads = [threading.Thread(target=grab) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({tuple(s[:4]) for s in states}) == 4
    assert len({s.ctypes.data for s in states}) == 4


def test_explicit_state_reproduces_walks():
    g = Graph([(a, b) for a in range(6) for b in range(a + 1, 6)], False, False)
    walks = [
        [
            g.generate_random_walk(20, 0.5, 2.0, 0, rng_state=new_state(9))
            for _ in range(3)
        ]
        for _ in range(2)
    ]
    assert walks[0] == walks[1]


def test_seeded_single_worker_training_is_reproducible():
    edges = [(a, (a * 7 + 3) % 50) for a in range(50)] + [(a, a + 1) for a in range(49)]
    vectors = []
    for _ in range(2):
        g = Graph(edges, False, False, verbose=False)
        n2v = Node2Vec(g, dim=8, walk_length=10, window=3, p=0.5, q=2, seed=3)
        n2v.train(epochs=2, verbose=False)
        vectors.append(n2v.wv.vectors.copy())
    np.testing.assert_array_equal(vectors[0], vectors[1])


def negative_counts(graph, exponent, draws=200_000):
    ids = _core._negatives(graph._core, exponent, new_state(0), draws)
    return np.bincount(ids, minlength=len(graph.node_names))


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_negatives_follow_in_strength_power(directed, weighted):
    edges = [(0, i, i) for i in range(1, 6)] + [(1, 2, 3), (2, 3, 1), (6, 0, 2)]
    if not weighted:
        edges = [e[:2] for e in edges]
    graph = Graph(edges, directed=directed, weighted=weighted, verbose=False)
    names = [int(x) for x in graph.node_names]
    strength = np.zeros(len(names))
    for a, b, *w in edges:
        w = w[0] if weighted else 1.0
        strength[names.index(b)] += w
        if not directed:
            strength[names.index(a)] += w
    expected = strength**0.75
    counts = negative_counts(graph, 0.75)
    assert (counts[expected == 0] == 0).all()
    nz = expected > 0
    assert (
        chisquare(counts[nz], expected[nz] / expected[nz].sum() * counts.sum()).pvalue
        > 1e-4
    )


def test_negatives_uniform_at_zero_exponent():
    graph = Graph(
        [(0, 1), (0, 2), (0, 3), (4, 0)], directed=True, weighted=False, verbose=False
    )
    counts = negative_counts(graph, 0.0)
    assert chisquare(counts).pvalue > 1e-4
