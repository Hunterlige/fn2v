"""Download, verify, and convert benchmark graphs.

Each dataset ends up in bench/data/<name>/ as:
  edges.edg         whitespace-separated "src dst" (or "src dst weight") lines, one per undirected edge
  meta.json         {"directed": bool, "weighted": bool, "n_nodes": int, "n_edges": int}
  labels.npz        node classification datasets: node ids + dense 0/1 label matrix
  linkpred.npz      link prediction datasets: held-out positive and negative node pairs
"""

import argparse
import gzip
import hashlib
import json
import logging
import urllib.request
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent / "data"
RAW = ROOT / "raw"

logger = logging.getLogger(__name__)

SOURCES = {
    "blogcatalog.mat": "https://github.com/phanein/deepwalk/raw/master/example_graphs/blogcatalog.mat",
    "Homo_sapiens.mat": "http://snap.stanford.edu/node2vec/Homo_sapiens.mat",
    "POS.mat": "http://snap.stanford.edu/node2vec/POS.mat",
    "ca-GrQc.txt.gz": "https://snap.stanford.edu/data/ca-GrQc.txt.gz",
    "p2p-Gnutella08.txt.gz": "https://snap.stanford.edu/data/p2p-Gnutella08.txt.gz",
    "com-youtube.ungraph.txt.gz": "https://snap.stanford.edu/data/bigdata/communities/com-youtube.ungraph.txt.gz",
    "com-lj.ungraph.txt.gz": "https://snap.stanford.edu/data/bigdata/communities/com-lj.ungraph.txt.gz",
}

HASHES_FILE = Path(__file__).resolve().parent / "dataset_hashes.json"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(fname):
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / fname
    if not path.exists():
        url = SOURCES[fname]
        logger.info("downloading %s", url)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    pinned = json.loads(HASHES_FILE.read_text()) if HASHES_FILE.exists() else {}
    digest = sha256(path)
    if fname in pinned and pinned[fname] != digest:
        raise SystemExit(
            f"{fname}: sha256 {digest} does not match pinned {pinned[fname]}"
        )
    if fname not in pinned:
        pinned[fname] = digest
        HASHES_FILE.write_text(json.dumps(pinned, indent=2, sort_keys=True) + "\n")
        logger.info("pinned %s sha256=%s", fname, digest)
    return path


def upper_edges(adj):
    adj = sp.coo_matrix(adj)
    adj = sp.coo_matrix(adj + adj.T)
    mask = adj.row < adj.col
    return adj.row[mask], adj.col[mask], adj.data[mask] / 2


def write_graph(name, src, dst, weights, directed, weighted, n_nodes):
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "edges.edg", "w") as f:
        if weighted:
            f.writelines(
                f"{a} {b} {w:.6g}\n"
                for a, b, w in zip(src.tolist(), dst.tolist(), weights.tolist())
            )
        else:
            f.writelines(f"{a} {b}\n" for a, b in zip(src.tolist(), dst.tolist()))
    meta = {
        "directed": directed,
        "weighted": weighted,
        "n_nodes": int(n_nodes),
        "n_edges": len(src),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out


def mat_dataset(name, fname, weighted):
    m = scipy.io.loadmat(fetch(fname))
    src, dst, w = upper_edges(m["network"])
    if not weighted:
        w = np.ones_like(w)
    present = np.unique(np.r_[src, dst])
    labels = sp.csr_matrix(m["group"]).toarray().astype(np.int8)[present]
    out = write_graph(name, src, dst, w, False, weighted, len(present))
    np.savez(out / "labels.npz", nodes=present, labels=labels)


def snap_edges(fname):
    rows = []
    with gzip.open(fetch(fname), "rt") as f:
        for line in f:
            if not line.startswith("#"):
                a, b = line.split()
                rows.append((int(a), int(b)))
    e = np.array(rows, dtype=np.int64)
    e = e[e[:, 0] != e[:, 1]]
    e = np.sort(e, axis=1)
    return np.unique(e, axis=0)


# Held-out edges keep both endpoints at degree >= 1, so every test node still gets an embedding.
def linkpred_dataset(name, fname, holdout=0.1, seed=0):
    e = snap_edges(fname)
    rng = np.random.default_rng(seed)
    deg = np.bincount(e.ravel())
    test = []
    for i in rng.permutation(len(e)):
        if len(test) >= holdout * len(e):
            break
        a, b = e[i]
        if deg[a] > 1 and deg[b] > 1:
            deg[a] -= 1
            deg[b] -= 1
            test.append(i)
    test = np.array(test)
    keep = np.ones(len(e), bool)
    keep[test] = False
    train, pos = e[keep], e[test]

    nodes = np.unique(train)
    existing = set(map(tuple, e.tolist()))
    neg = []
    while len(neg) < len(pos):
        a, b = sorted(rng.choice(nodes, 2, replace=False).tolist())
        if (a, b) not in existing:
            existing.add((a, b))
            neg.append((a, b))
    out = write_graph(name, train[:, 0], train[:, 1], None, False, False, len(nodes))
    np.savez(out / "linkpred.npz", pos=pos, neg=np.array(neg))


def plain_dataset(name, fname):
    e = snap_edges(fname)
    write_graph(name, e[:, 0], e[:, 1], None, False, False, len(np.unique(e)))


DATASETS = {
    "blogcatalog": lambda: mat_dataset(
        "blogcatalog", "blogcatalog.mat", weighted=False
    ),
    "ppi": lambda: mat_dataset("ppi", "Homo_sapiens.mat", weighted=False),
    "pos": lambda: mat_dataset("pos", "POS.mat", weighted=True),
    "grqc": lambda: linkpred_dataset("grqc", "ca-GrQc.txt.gz"),
    "gnutella08": lambda: linkpred_dataset("gnutella08", "p2p-Gnutella08.txt.gz"),
    "youtube": lambda: plain_dataset("youtube", "com-youtube.ungraph.txt.gz"),
    "livejournal": lambda: plain_dataset("livejournal", "com-lj.ungraph.txt.gz"),
}


def ensure(name):
    if not (ROOT / name / "meta.json").exists():
        DATASETS[name]()
    return ROOT / name


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=["blogcatalog", "ppi", "grqc"])
    for name in ap.parse_args().names:
        print(name, json.loads((ensure(name) / "meta.json").read_text()))
