"""Exact distribution gate for node2vec walks.

Samples walks from `Graph.sampler` (the sampler behind `Graph.generate_random_walk`), in each walk mode,
and compares every observed transition against exact node2vec probabilities:

  first step   P(x | v)    ∝ w(v, x)
  later steps  P(x | t, v) ∝ w(v, x) · α(t, x),  α = 1/p if x == t, 1 if x ∈ N_out(t), 1/q otherwise

N_out(t) are the out-neighbors of t (fastnode2vec semantics; equal to N(t) for undirected graphs).
node2vec+ cases (extend=True) use the α of `alpha_plus` instead.
Each case pools a chi-square statistic over all visited states. Cells are merged within a state until
each has an expected count >= 5. The suite fails at a Bonferroni-corrected overall alpha of 1e-6, so a
correct sampler essentially never fails while a wrong kernel fails with near certainty at these sample sizes.
"""

from collections import defaultdict

import numpy as np
import pytest
from scipy.stats import chi2

from fn2v import Graph
from fn2v.rng import new_state

ALPHA = 1e-6
WALK_LENGTH = 6


def triangle_tail():
    return [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)], False, False


def clique_pendant():
    e = [(a, b) for a in range(5) for b in range(a + 1, 5)]
    return e + [(0, 5), (5, 6)], False, False


def clique_pendant_weighted():
    e, _, _ = clique_pendant()
    return [(a, b, float(1 + (3 * i) % 7)) for i, (a, b) in enumerate(e)], False, True


def directed_with_sink():
    return [(0, 1), (1, 2), (2, 0), (1, 3), (3, 1), (2, 4), (0, 2), (4, 5)], True, False


def directed_weighted():
    e = [
        (0, 1, 2.0),
        (1, 2, 1.0),
        (2, 0, 3.0),
        (1, 0, 0.5),
        (2, 1, 4.0),
        (0, 3, 1.0),
        (3, 2, 2.0),
        (3, 0, 1.0),
    ]
    return e, True, True


# Weights span six orders of magnitude, so most alias slots point elsewhere.
def skewed_weighted():
    e = [(0, i, 10.0 ** (i % 7 - 3)) for i in range(1, 30)]
    e += [(i, i + 1, 10.0 ** ((5 * i) % 7 - 3)) for i in range(1, 29)]
    return e, False, True


# Node 0 has degree 2000, which exercises the high-degree membership path when it is the previous node.
def hub():
    leaves = range(1, 2001)
    e = [(0, i) for i in leaves]
    e += [(i, i + 1) for i in range(1, 2000)]
    e += [(2001 + k, 1 + 40 * k) for k in range(50)]
    return e, False, False


GRAPHS = {
    "triangle_tail": triangle_tail,
    "clique_pendant": clique_pendant,
    "clique_pendant_weighted": clique_pendant_weighted,
    "directed_with_sink": directed_with_sink,
    "directed_weighted": directed_weighted,
    "skewed_weighted": skewed_weighted,
    "hub": hub,
}

PQ = [(1.0, 1.0), (0.25, 4.0), (4.0, 0.25), (0.1, 10.0)]
WEIGHTED = ["clique_pendant_weighted", "directed_weighted", "skewed_weighted"]
# (graph, p, q, extend, mode); mode None is the automatic choice, which is "precomp" on these small graphs.
CASES = (
    [(g, p, q, False, None) for g in GRAPHS for p, q in PQ if g != "hub"]
    + [("hub", 0.25, 4.0, False, None), ("hub", 4.0, 0.25, False, None)]
    + [(g, p, q, False, "rejection") for g in GRAPHS for p, q in PQ[1:]]
    + [(g, p, q, False, "rejection_bitset") for g in GRAPHS for p, q in PQ[1:]]
    + [(g, p, q, True, None) for g in WEIGHTED for p, q in PQ[1:]]
    + [(g, p, q, True, "rejection") for g in WEIGHTED for p, q in PQ[1:]]
)


def adjacency(edges, directed, weighted):
    adj = defaultdict(dict)
    for e in edges:
        a, b = e[0], e[1]
        w = e[2] if weighted else 1.0
        adj[a][b] = adj[a].get(b, 0.0) + w
        if not directed:
            adj[b][a] = adj[b].get(a, 0.0) + w
    return adj


def noise_thresholds(adj, gamma=0.0):
    return {
        v: max(np.mean(list(n.values())) + gamma * np.std(list(n.values())), 0.0)
        for v, n in adj.items()
    }


# node2vec+ (Liu et al. 2023), following PecanPy's `get_extended_normalized_probs`.
def alpha_plus(adj, th, prev, cur, x, p, q):
    if x == prev:
        return 1 / p
    w_tx = adj[prev].get(x, 0.0)
    if w_tx > 0 and w_tx >= th[x]:
        return 1.0
    if adj[cur][x] < th[cur]:
        return min(1.0, 1 / q)
    return 1 / q + (1 - 1 / q) * (w_tx / th[x] if w_tx > 0 else 0.0)


def exact_next(adj, prev, cur, p, q, th=None):
    nbrs = adj.get(cur, {})
    if prev is None:
        probs = dict(nbrs)
    else:
        out_prev = adj.get(prev, {})
        probs = {}
        for x, w in nbrs.items():
            if th is not None:
                alpha = alpha_plus(adj, th, prev, cur, x, p, q)
            else:
                alpha = 1 / p if x == prev else (1.0 if x in out_prev else 1 / q)
            probs[x] = w * alpha
    total = sum(probs.values())
    return {x: v / total for x, v in probs.items()}


# Merge cells, smallest first, until each expects >= min_expected so the chi-square approximation holds.
def merged_chi2(counts, probs, min_expected=20):
    n = sum(counts.values())
    groups = []
    obs_acc = exp_acc = 0.0
    for x in sorted(probs, key=probs.get):
        obs_acc += counts.get(x, 0)
        exp_acc += n * probs[x]
        if exp_acc >= min_expected:
            groups.append([obs_acc, exp_acc])
            obs_acc = exp_acc = 0.0
    if exp_acc > 0:
        if not groups:
            return 0.0, 0
        groups[-1][0] += obs_acc
        groups[-1][1] += exp_acc
    stat = sum((o - e) ** 2 / e for o, e in groups)
    return stat, len(groups) - 1


def sample(graph, sampler, starts, n_walks, rng):
    names = graph.node_names.tolist()
    index = {name: i for i, name in enumerate(names)}
    state = new_state()
    for s in rng.choice(starts, n_walks):
        walk = sampler.walk(index[s], WALK_LENGTH, state)
        yield [int(names[x]) for x in walk]


@pytest.mark.parametrize("name,p,q,extend,mode", CASES)
def test_walk_distribution(name, p, q, extend, mode):
    edges, directed, weighted = GRAPHS[name]()
    graph = Graph(edges, directed=directed, weighted=weighted, verbose=False)
    if mode is None:
        sampler = graph.sampler(p, q, extend)
        assert sampler.mode == ("first_order" if p == q == 1 else "precomp")
    else:
        sampler = graph._core.sampler(p, q, extend, 0.0, mode)
    adj = adjacency(edges, directed, weighted)
    th = noise_thresholds(adj) if extend else None
    rng = np.random.default_rng()
    starts = (
        [0] * 9 + [1] if name == "hub" else sorted({n for e in edges for n in e[:2]})
    )
    n_walks = 60_000 if name == "hub" else 20_000

    counts = defaultdict(lambda: defaultdict(int))
    for walk in sample(graph, sampler, np.array(starts), n_walks, rng):
        prev = None
        for j in range(1, len(walk)):
            counts[(prev, walk[j - 1])][walk[j]] += 1
            prev = walk[j - 1]
        last = walk[-1]
        if len(walk) < WALK_LENGTH:
            assert not adj.get(last), (
                f"walk {walk} stopped early at {last}, which has out-neighbors"
            )

    stat = dof = 0
    for (prev, cur), obs in counts.items():
        probs = exact_next(adj, prev, cur, p, q, th)
        impossible = set(obs) - set(probs)
        assert not impossible, (
            f"transition ({prev}, {cur}) -> {impossible} has probability 0"
        )
        s, d = merged_chi2(obs, probs)
        stat += s
        dof += d

    assert dof > 0
    pvalue = chi2.sf(stat, dof)
    assert pvalue > ALPHA / len(CASES), (
        f"{name} p={p} q={q} extend={extend} mode={mode}: chi2={stat:.1f} dof={dof} pvalue={pvalue:.2e}"
    )
