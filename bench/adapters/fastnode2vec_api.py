"""fastnode2vec API. `fastnode2vec` imports the pinned PyPI release; `fn2v` imports this repo."""

import importlib

from .common import phase, read_edges


def run(impl, edges_path, meta, params, phases):
    with phase(phases, "import"):
        lib = importlib.import_module(impl)
        Graph, Node2Vec = lib.Graph, lib.Node2Vec

    with phase(phases, "load"):
        edges = read_edges(edges_path, meta["weighted"])
        graph = Graph(
            edges, directed=meta["directed"], weighted=meta["weighted"], verbose=False
        )

    with phase(phases, "init"):
        n2v = Node2Vec(
            graph,
            dim=params["dim"],
            walk_length=params["walk_length"],
            window=params["window"],
            p=params["p"],
            q=params["q"],
            workers=params["workers"],
            seed=params["seed"],
            negative=params["negative"],
        )

    with phase(phases, "train"):
        work = n2v.train(epochs=params["walks_per_node"], verbose=False)

    extra = {}
    if isinstance(work, dict):
        extra["work"] = work
    return list(n2v.wv.index_to_key), n2v.wv.vectors, extra
