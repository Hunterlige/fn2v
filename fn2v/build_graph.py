import pickle
from pathlib import Path

from .graph import Graph


def build_graph(filename, directed, weighted, n_edges=None, cache=False):
    filename = Path(filename)
    cached = filename.parent / (filename.name + ".graph.pk")

    if cache and cached.exists():
        print(f"Using cached graph from {cached}.")
        with open(cached, "rb") as f:
            return pickle.load(f)

    def make_edges():
        if filename.name.endswith(".gz"):
            import gzip

            opener = gzip.open
        else:
            opener = open
        with opener(filename, "rt") as f:
            for row in f:
                if row.startswith("#"):
                    continue
                yield row.split()

    graph = Graph(
        make_edges(), directed=directed, weighted=weighted, number_of_edges=n_edges
    )

    if cache:
        with open(cached, "wb") as f:
            pickle.dump(graph, f)

    return graph


if __name__ == "__main__":
    import click

    @click.command()
    @click.argument("filename", type=click.Path(exists=True))
    @click.option("--directed", is_flag=True)
    @click.option("--weighted", is_flag=True)
    @click.option("--n-edges", type=int, default=None)
    def _build_graph(filename, directed, weighted, n_edges=None):
        return build_graph(filename, directed, weighted, n_edges, cache=True)

    _build_graph()
