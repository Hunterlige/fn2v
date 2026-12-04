"""Speed and accuracy of node2vec implementations, timed end to end with hyperfine 2.

    uv run bench/benchmark.py
    uv run bench/benchmark.py --impls fn2v --datasets blogcatalog

Each implementation runs in its own uv project under bench/impls/ with the same Python and pins, so runs
differ only in code. `fn2v` is reinstalled from this repo before every benchmark. Results go to bench/out/: one hyperfine JSON and Markdown per case, and summary.{md,json}.
"""

import argparse
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import datasets
import quality

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
OUT = BENCH / "out"
IMPLS = BENCH / "impls"

logger = logging.getLogger(__name__)

PROJECTS = {
    "fn2v": IMPLS / "fn2v",
    "fastnode2vec": IMPLS / "fastnode2vec",
    "corvic-engine": IMPLS / "corvic-engine",
    "node2vec": IMPLS / "node2vec",
    "mlx-graphs": IMPLS / "mlx-graphs",
    "torch-geometric": IMPLS / "torch-geometric",
}
# Comparison-only implementations, left out unless named in --impls.
OPT_IN = {"node2vec", "mlx-graphs", "torch-geometric"}
UNWEIGHTED_ONLY = {"corvic-engine", "mlx-graphs", "torch-geometric"}
DEFAULT_CASES = ["blogcatalog:1:1", "blogcatalog:0.25:4", "ppi:0.25:4", "grqc:1:1"]
METRICS = "time_wall_clock,time_cpu,memory_peak_resident"


def csv(value):
    return [v for v in value.split(",") if v]


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--impls",
        type=csv,
        default=[i for i in PROJECTS if i not in OPT_IN],
        help=f"comma-separated subset of {','.join(PROJECTS)} (default: all but {','.join(sorted(OPT_IN))})",
    )
    ap.add_argument(
        "--exclude",
        type=csv,
        default=[],
        help="comma-separated implementations to skip",
    )
    ap.add_argument("--cases", nargs="+", default=DEFAULT_CASES, metavar="DATASET:P:Q")
    ap.add_argument(
        "--datasets", type=csv, default=None, help="keep only cases on these datasets"
    )
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument(
        "--cooldown", type=float, default=1.0, help="seconds of sleep before each run"
    )
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--walk-length", type=int, default=80)
    ap.add_argument("--walks-per-node", type=int, default=10)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--negative", type=int, default=5)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument(
        "--no-quality", action="store_true", help="skip the accuracy column"
    )
    args = ap.parse_args()
    unknown = set(args.impls + args.exclude) - set(PROJECTS)
    if unknown:
        ap.error(f"unknown implementations: {', '.join(sorted(unknown))}")
    args.impls = [i for i in args.impls if i not in args.exclude]
    args.cases = [parse_case(c) for c in args.cases]
    if args.datasets:
        args.cases = [c for c in args.cases if c[0] in args.datasets]
    return args


def parse_case(text):
    dataset, p, q = text.split(":")
    return dataset, float(p), float(q)


def case_name(case):
    dataset, p, q = case
    return f"{dataset}-p{p:g}-q{q:g}"


def python_of(project):
    return project / ".venv" / "bin" / "python"


def sync(project):
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PYTHON")}
    cmd = ["uv", "sync", "--quiet", "--directory", str(project)]
    cmd += ["--python", (project / ".python-version").read_text().strip()]
    if project.name in ("fn2v", "corvic-engine"):
        # A path dependency is only rebuilt when its metadata changes, so force it.
        cmd += ["--reinstall-package", project.name]
    logger.info("syncing %s", project.relative_to(ROOT))
    subprocess.run(cmd, check=True, env=env)


def run_command(impl, case, args, out):
    dataset, p, q = case
    cmd = [
        str(python_of(PROJECTS[impl])),
        str(BENCH / "run_impl.py"),
        "--impl",
        impl,
        "--dataset",
        dataset,
        "--p",
        f"{p:g}",
        "--q",
        f"{q:g}",
        "--dim",
        str(args.dim),
        "--walk-length",
        str(args.walk_length),
        "--walks-per-node",
        str(args.walks_per_node),
        "--window",
        str(args.window),
        "--negative",
        str(args.negative),
        "--workers",
        str(args.workers),
        "--out",
        str(out),
    ]
    return shlex.join(cmd)


def hyperfine(case, impls, args):
    name = case_name(case)
    cmd = [
        "hyperfine",
        "--shell=none",
        "--runs",
        str(args.runs),
        "--warmup",
        str(args.warmup),
        "--metrics",
        METRICS,
        "--export-json",
        str(OUT / f"{name}.json"),
        "--export-markdown",
        str(OUT / f"{name}.md"),
    ]
    if args.cooldown:
        cmd += ["--prepare", f"sleep {args.cooldown:g}"]
    for impl in impls:
        cmd += [
            "-n",
            impl,
            run_command(impl, case, args, OUT / f"emb-{impl}-{name}.npz"),
        ]
    logger.info("\n%s", name)
    subprocess.run(cmd, check=True)
    results = json.loads((OUT / f"{name}.json").read_text())
    if results.get("schema_version") != 2:
        sys.exit("needs hyperfine 2.x (JSON schema_version 2)")
    return {r["name"]: r["summary"] for r in results["results"]}


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if shutil.which("hyperfine") is None:
        sys.exit("hyperfine not found; install hyperfine 2.x (brew install hyperfine)")
    OUT.mkdir(exist_ok=True)

    for dataset in sorted({c[0] for c in args.cases}):
        datasets.ensure(dataset)
    for project in dict.fromkeys(PROJECTS[i] for i in args.impls):
        sync(project)

    rows = []
    for case in args.cases:
        impls = args.impls
        meta = json.loads((datasets.ensure(case[0]) / "meta.json").read_text())
        if meta["weighted"]:
            impls = [i for i in impls if i not in UNWEIGHTED_ONLY]
        summaries = hyperfine(case, impls, args)
        baseline = summaries.get("fastnode2vec", summaries[impls[0]])[
            "time_wall_clock"
        ]["median"]
        for impl in impls:
            s = summaries[impl]
            row = {
                "case": case_name(case),
                "impl": impl,
                "median_s": s["time_wall_clock"]["median"],
                "stddev_s": s["time_wall_clock"]["stddev"],
                "speedup": baseline / s["time_wall_clock"]["median"],
                "cpu_s": s["time_cpu"]["median"],
                "peak_rss_mib": s.get("memory_peak_resident", {}).get("median", 0)
                / 2**20,
            }
            if not args.no_quality and quality.has_task(case[0]):
                result = quality.evaluate(
                    OUT / f"emb-{impl}-{case_name(case)}.npz", case[0]
                )
                row["metric"] = quality.PRIMARY_METRIC[result["task"]]
                row["quality"] = quality.primary_value(result)
                print(f"  {impl}: {row['metric']} {row['quality']:.4f}")
            rows.append(row)

    # Keep rows of cases this run didn't touch, so cases can be run in separate invocations.
    summary = OUT / "summary.json"
    if summary.exists():
        ran = {r["case"] for r in rows}
        rows += [r for r in json.loads(summary.read_text()) if r["case"] not in ran]
    summary.write_text(json.dumps(rows, indent=2) + "\n")
    table = render(rows, with_quality=not args.no_quality)
    (OUT / "summary.md").write_text(table)
    print(f"\nsummary: {(OUT / 'summary.md').relative_to(ROOT)}")


def render(rows, with_quality):
    head = "| case | impl | median s | ± s | speedup vs fastnode2vec | CPU s | peak RSS MiB |"
    sep = "|---|---|---:|---:|---:|---:|---:|"
    if with_quality:
        head += " accuracy |"
        sep += "---:|"
    lines = [head, sep]
    for r in sorted(rows, key=lambda r: (r["case"], r["median_s"])):
        line = (
            f"| {r['case']} | {r['impl']} | {r['median_s']:.2f} | {r['stddev_s'] or 0:.2f} | "
            f"{r['speedup']:.2f}x | {r['cpu_s']:.1f} | {r['peak_rss_mib']:.0f} |"
        )
        if with_quality:
            line += f" {r['metric']} {r['quality']:.4f} |" if "metric" in r else " — |"
        lines.append(line)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
