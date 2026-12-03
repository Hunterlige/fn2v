"""PyTorch Geometric Node2Vec on CPU, trained as in PyG's examples/node2vec.py. It has no edge weights."""

from .common import indexed_edges, phase


def run(impl, edges_path, meta, params, phases):
    if meta["weighted"]:
        raise SystemExit("torch-geometric Node2Vec does not support weighted graphs")

    with phase(phases, "import"):
        import torch
        from torch_geometric.nn import Node2Vec

    torch.set_num_threads(params["workers"])
    if params["seed"] is not None:
        torch.manual_seed(params["seed"])

    with phase(phases, "load"):
        names, edges = indexed_edges(edges_path, meta["directed"])
        edge_index = torch.from_numpy(edges)

    # context_size counts the start node and looks forward only, so window + 1 sees the
    # same nodes ahead as gensim's window; one epoch samples walks_per_node walks per node.
    with phase(phases, "init"):
        model = Node2Vec(
            edge_index,
            embedding_dim=params["dim"],
            walk_length=params["walk_length"],
            context_size=params["window"] + 1,
            walks_per_node=params["walks_per_node"],
            p=params["p"],
            q=params["q"],
            num_negative_samples=params["negative"],
            num_nodes=len(names),
            sparse=True,
        )
        loader = model.loader(batch_size=128, shuffle=True)
        optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=0.01)

    with phase(phases, "train"):
        model.train()
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = model.loss(pos_rw, neg_rw)
            loss.backward()
            optimizer.step()

    return names, model.embedding.weight.detach().numpy(), {}
