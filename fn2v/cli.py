import logging

import click

from .build_graph import build_graph
from .node2vec import Node2Vec

logger = logging.getLogger(__name__)


@click.command()
@click.argument("filename", type=click.Path(exists=True))
@click.option("--directed", is_flag=True)
@click.option("--weighted", is_flag=True)
@click.option(
    "--cache",
    is_flag=True,
    help="Reuse the graph from FILENAME.fn2v, writing it if stale.",
)
@click.option("--dim", type=int, required=True)
@click.option("--p", type=float, default=1)
@click.option("--q", type=float, default=1)
@click.option("--walk-length", type=int, required=True)
@click.option("--context", type=int, default=10)
@click.option("--epochs", type=int, required=True)
@click.option("--workers", type=int, default=1)
@click.option("--batch-walks", type=int, default=None)
@click.option("--ns-exponent", type=float, default=0.75)
@click.option("--shared-negatives/--no-shared-negatives", default=True)
@click.option("--output", type=click.Path(), default=None)
@click.option("--format", "fmt", type=click.Choice(["npz", "word2vec"]), default="npz")
def node2vec(
    filename: str,
    directed: bool,
    weighted: bool,
    cache: bool,
    dim: int,
    p: float,
    q: float,
    walk_length: int,
    context: int,
    epochs: int,
    workers: int,
    batch_walks: int | None,
    ns_exponent: float,
    shared_negatives: bool,
    output: str | None,
    fmt: str,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    graph = build_graph(filename, directed, weighted, cache=cache)
    n2v = Node2Vec(
        graph,
        dim,
        walk_length,
        window=context,
        p=p,
        q=q,
        workers=workers,
        batch_walks=batch_walks,
        ns_exponent=ns_exponent,
        shared_negatives=shared_negatives,
    )
    logger.info("Graph loaded")

    n2v.train(epochs)

    if output is None:
        output = filename + ".wv"
    if fmt == "word2vec":
        n2v.wv.save_word2vec_format(output)
    else:
        n2v.wv.save(output)


if __name__ == "__main__":
    node2vec()
