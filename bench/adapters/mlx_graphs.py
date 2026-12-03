"""mlx-graphs Node2Vec on the Apple GPU, trained with Adam like PyG's example. It has no edge weights."""

from .common import indexed_edges, phase


def run(impl, edges_path, meta, params, phases):
    if meta["weighted"]:
        raise SystemExit("mlx-graphs Node2Vec does not support weighted graphs")

    with phase(phases, "import"):
        import mlx.core as mx
        import mlx.optimizers as optim
        import numpy as np
        from mlx import nn
        from mlx_graphs.algorithms import Node2Vec

    if params["seed"] is not None:
        mx.random.seed(params["seed"])
        np.random.seed(params["seed"])

    with phase(phases, "load"):
        names, edges = indexed_edges(edges_path, meta["directed"])
        edge_index = mx.array(edges)

    # Same mapping as the torch-geometric adapter: context_size = window + 1, one epoch.
    with phase(phases, "init"):
        model = Node2Vec(
            edge_index,
            embedding_dim=params["dim"],
            walk_length=params["walk_length"],
            context_size=params["window"] + 1,
            num_nodes=len(names),
            walks_per_node=params["walks_per_node"],
            p=params["p"],
            q=params["q"],
            num_negative_samples=params["negative"],
        )
        mx.eval(model.parameters())
        optimizer = optim.Adam(learning_rate=0.01)
        loss_and_grad = nn.value_and_grad(model, model.loss)

    with phase(phases, "train"):
        for pos_rw, neg_rw in model.dataloader(batch_size=128):
            loss, grads = loss_and_grad(pos_rw, neg_rw)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss)

    return names, np.array(model.embedding.weight), {}
