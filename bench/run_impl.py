"""What hyperfine times: one implementation on one dataset with one parameter set.

Writes <out> (npz with node names and vectors) and <out>.json (phase timers, work counters).
"""

import argparse
import importlib
import json
import time
from pathlib import Path

T0 = time.perf_counter()

from adapters.common import save_embeddings

BENCH = Path(__file__).resolve().parent

ADAPTERS = {
    "fn2v": "fastnode2vec_api",
    "fastnode2vec": "fastnode2vec_api",
    "corvic-engine": "corvic_engine",
    "node2vec": "node2vec_pypi",
    "mlx-graphs": "mlx_graphs",
    "torch-geometric": "torch_geometric",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True, choices=sorted(ADAPTERS))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--q", type=float, required=True)
    ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--walk-length", type=int, required=True)
    ap.add_argument("--walks-per-node", type=int, required=True)
    ap.add_argument("--window", type=int, required=True)
    ap.add_argument("--negative", type=int, required=True)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    params = {
        k: v for k, v in vars(args).items() if k not in ("impl", "dataset", "out")
    }
    data = BENCH / "data" / args.dataset
    meta = json.loads((data / "meta.json").read_text())

    adapter = importlib.import_module(f"adapters.{ADAPTERS[args.impl]}")
    phases = {"startup": time.perf_counter() - T0}
    names, vectors, extra = adapter.run(
        args.impl, data / "edges.edg", meta, params, phases
    )

    t = time.perf_counter()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_embeddings(out, names, vectors)
    phases["save"] = time.perf_counter() - t
    phases["total"] = time.perf_counter() - T0
    sidecar = dict(
        impl=args.impl, dataset=args.dataset, params=params, phases=phases, **extra
    )
    Path(str(out) + ".json").write_text(json.dumps(sidecar, indent=2) + "\n")


if __name__ == "__main__":
    main()
