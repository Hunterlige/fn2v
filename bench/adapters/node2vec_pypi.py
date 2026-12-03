"""node2vec 0.5.0 from PyPI (eliorc/node2vec): networkx graph, joblib walks, gensim Word2Vec."""

from .common import phase, read_edges


def run(impl, edges_path, meta, params, phases):
    with phase(phases, "import"):
        import networkx as nx
        from node2vec import Node2Vec

    with phase(phases, "load"):
        graph = nx.DiGraph() if meta["directed"] else nx.Graph()
        if meta["weighted"]:
            graph.add_weighted_edges_from(read_edges(edges_path, True))
        else:
            graph.add_edges_from(read_edges(edges_path, False))

    # Precomputes the transition probabilities and samples every walk up front.
    with phase(phases, "init"):
        n2v = Node2Vec(
            graph,
            dimensions=params["dim"],
            walk_length=params["walk_length"],
            num_walks=params["walks_per_node"],
            p=params["p"],
            q=params["q"],
            workers=params["workers"],
            seed=params["seed"],
            quiet=True,
        )

    # One pass over walks_per_node walks per node, as fastnode2vec trains; gensim defaults to 5 epochs.
    with phase(phases, "train"):
        model = n2v.fit(
            window=params["window"],
            negative=params["negative"],
            min_count=1,
            epochs=1,
            seed=1 if params["seed"] is None else params["seed"],
        )

    return list(model.wv.index_to_key), model.wv.vectors, {}
