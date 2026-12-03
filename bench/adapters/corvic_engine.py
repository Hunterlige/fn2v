"""corvic-engine node2vec. It has no edge weights and ignores the seed."""

from .common import phase


def run(impl, edges_path, meta, params, phases):
    if meta["weighted"]:
        raise SystemExit("corvic-engine does not support weighted graphs")

    with phase(phases, "import"):
        import polars as pl
        from corvic_engine.embed import node2vec

    with phase(phases, "load"):
        edges = pl.read_csv(
            edges_path,
            separator=" ",
            has_header=False,
            new_columns=["src", "dst"],
            schema_overrides={"src": pl.String, "dst": pl.String},
        )
        space = node2vec.Space(edges, directed=meta["directed"])

    with phase(phases, "init"):
        n2v = node2vec.Node2Vec(
            space,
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
        n2v.train(epochs=params["walks_per_node"], verbose=False)

    df = n2v.wv.to_polars(flatten_single_field=True)
    return df["id"].to_list(), n2v.wv.vectors, {}
