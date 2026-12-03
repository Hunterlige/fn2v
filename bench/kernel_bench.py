"""Train-only timing of the SGNS kernel, with an optional quality check.

uv run python bench/kernel_bench.py grqc --workers 1 --reps 5
uv run python bench/kernel_bench.py grqc --workers 14 --seeds 5 --quality
"""

import argparse
import hashlib
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quality

from fn2v import Graph, Node2Vec

DATA = Path(__file__).resolve().parent / "data"
PARAMS = {
    "grqc": (1.0, 1.0),
    "blogcatalog": (0.25, 4.0),
    "ppi": (0.25, 4.0),
    "pos": (1.0, 1.0),
}


def run(graph, args, seed):
    p, q = PARAMS[args.dataset]
    model = Node2Vec(
        graph,
        dim=args.dim,
        walk_length=80,
        window=args.window,
        p=p,
        q=q,
        workers=args.workers,
        seed=seed,
        **args.extra,
    )
    t0 = time.perf_counter()
    work = model.train(args.epochs, verbose=False)
    return time.perf_counter() - t0, work, model.wv


def score(wv, dataset):
    index = {str(name): i for i, name in enumerate(wv.index_to_key)}
    vectors = np.asarray(wv.vectors, dtype=np.float32)
    meta = DATA / dataset
    if (meta / "linkpred.npz").exists():
        return quality.linkpred(index, vectors, meta / "linkpred.npz")["auc"]
    return quality.classification(index, vectors, meta / "labels.npz")["micro_f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=sorted(PARAMS))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=0)
    ap.add_argument("--quality", action="store_true")
    ap.add_argument("--opt", action="append", default=[], help="key=value for Node2Vec")
    args = ap.parse_args()
    args.extra = {k: eval(v) for k, v in (o.split("=", 1) for o in args.opt)}

    meta = __import__("json").loads((DATA / args.dataset / "meta.json").read_text())
    graph = Graph.from_file(
        DATA / args.dataset / "edges.edg",
        directed=meta["directed"],
        weighted=meta["weighted"],
    )
    times, scores = [], []
    seeds = range(args.seeds) if args.seeds else [0] * args.reps
    for seed in seeds:
        dt, work, wv = run(graph, args, seed)
        times.append(dt)
        if args.quality:
            scores.append(score(wv, args.dataset))
        digest = hashlib.sha1(np.ascontiguousarray(wv.vectors).tobytes()).hexdigest()[
            :10
        ]
        print(
            f"seed={seed} train={dt:.3f}s walks={work['walks']} tokens={work['tokens']} "
            f"sha={digest}" + (f" score={scores[-1]:.4f}" if scores else ""),
            flush=True,
        )
    med = statistics.median(times)
    spread = (max(times) - min(times)) / med
    print(f"median={med:.3f}s spread={spread:.1%} n={len(times)}")
    if scores:
        print(
            f"score={statistics.mean(scores):.4f}±{statistics.stdev(scores) if len(scores) > 1 else 0:.4f}"
        )


if __name__ == "__main__":
    main()
