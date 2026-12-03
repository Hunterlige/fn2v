from pathlib import Path

from .graph import Graph


def build_graph(filename, directed, weighted, cache=False):
    if not cache:
        return Graph.from_file(filename, directed=directed, weighted=weighted)
    source = Path(filename)
    cached = source.with_name(source.name + ".fn2v")
    if cached.exists() and cached.stat().st_mtime >= source.stat().st_mtime:
        try:
            graph = Graph.load(cached)
        except (OSError, ValueError):
            graph = None
        if graph is not None and (graph.directed, graph.weighted) == (
            directed,
            weighted,
        ):
            return graph
    graph = Graph.from_file(filename, directed=directed, weighted=weighted)
    graph.save(cached)
    return graph
