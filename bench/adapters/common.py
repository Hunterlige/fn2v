import time
from contextlib import contextmanager

import numpy as np


@contextmanager
def phase(phases, name):
    t = time.perf_counter()
    yield
    phases[name] = phases.get(name, 0.0) + time.perf_counter() - t


def read_edges(path, weighted):
    with open(path) as f:
        if weighted:
            return [(a, b, float(w)) for a, b, w in (line.split() for line in f)]
        return [tuple(line.split()) for line in f]


def save_embeddings(path, names, vectors):
    np.savez(
        path,
        names=np.asarray(names).astype(str),
        vectors=np.asarray(vectors, dtype=np.float32),
    )


def indexed_edges(path, directed):
    names, ids, pairs = [], {}, []
    for a, b in read_edges(path, weighted=False):
        for n in (a, b):
            if n not in ids:
                ids[n] = len(names)
                names.append(n)
        pairs.append((ids[a], ids[b]))
    edges = np.asarray(pairs, dtype=np.int64).T
    if not directed:
        edges = np.concatenate([edges, edges[::-1]], axis=1)
    return names, edges
