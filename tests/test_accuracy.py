"""Embedding accuracy on real graphs, against floors measured on fastnode2vec 0.0.7.

Each floor is mean - max(4 sd, 0.005) over 5 runs of the original implementation with the parameters below
(dim 128, walk length 80, 10 walks per node, window 10, 5 negatives), so a correct implementation fails
by chance far less than once per thousand runs. Metrics: micro-F1 of one-vs-rest logistic regression on
50% of nodes (BlogCatalog, PPI, POS) and ROC-AUC of held-out edges by cosine similarity (ca-GrQc).
"""

import os

import datasets
import pytest
import quality
from adapters.common import save_embeddings

from fn2v import Graph, Node2Vec

CASES = [
    ("blogcatalog", 1.0, 1.0, 0.3438),
    ("blogcatalog", 0.25, 4.0, 0.3370),
    ("ppi", 0.25, 4.0, 0.1821),
    ("grqc", 1.0, 1.0, 0.9475),
    ("pos", 0.5, 2.0, 0.4443),
]


def read_graph(path, weighted):
    with open(path / "edges.edg") as f:
        if weighted:
            edges = [(a, b, float(w)) for a, b, w in (line.split() for line in f)]
        else:
            edges = [tuple(line.split()) for line in f]
    return Graph(edges, directed=False, weighted=weighted, verbose=False)


@pytest.mark.slow
@pytest.mark.parametrize("dataset,p,q,floor", CASES, ids=lambda v: str(v))
def test_accuracy(dataset, p, q, floor, tmp_path):
    path = datasets.ensure(dataset)
    graph = read_graph(path, weighted=dataset == "pos")
    n2v = Node2Vec(
        graph, dim=128, walk_length=80, window=10, p=p, q=q, workers=os.cpu_count()
    )
    n2v.train(epochs=10, verbose=False)

    emb = tmp_path / "emb.npz"
    save_embeddings(emb, n2v.wv.index_to_key, n2v.wv.vectors)
    result = quality.evaluate(emb, dataset)
    assert result["missing_nodes"] == 0
    assert quality.primary_value(result) >= floor, result
