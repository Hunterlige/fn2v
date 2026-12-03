import os
from collections.abc import Iterable
from os import PathLike
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .rng import thread_state

_RUST_ID_DTYPES = {np.dtype(t) for t in (np.int32, np.int64, np.uint32, np.uint64)}


class Graph:
    """Graph object to be used for sampling Node2Vec-style walks.

    Nodes are relabeled by descending degree, so `node_names[i]` is the name of node id `i`.
    """

    def __init__(
        self,
        edges: Iterable[tuple[Any, ...]],
        directed: bool,
        weighted: bool,
        verbose: bool = True,
        number_of_edges: int | None = None,
    ) -> None:
        """Create new Graph object.

        Parameters
        ------------
        edges: Iterable
            Iterable of tuples with the edges of the graph: (src, dst) for an
            unweighted graph, (src, dst, weight) for a weighted one.
        directed: bool
            Whether to load the graph as directed or undirected.
        weighted: bool
            Whether to expect the graph has weights.
        verbose: bool = True
            Kept for compatibility; loading shows no progress bar.
        number_of_edges: Optional[int] = None
            Kept for compatibility.
        """
        ids: dict[Any, int] = {}
        src: list[int] = []
        dst: list[int] = []
        data: list[float] = []
        for tpl in edges:
            if weighted:
                a, b, w = tpl
                data.append(w)
            else:
                a, b = tpl
            src.append(ids.setdefault(a, len(ids)))
            dst.append(ids.setdefault(b, len(ids)))
        names = np.empty(len(ids), dtype=object)
        names[:] = list(ids)
        self._init(names, src, dst, data if weighted else None, directed)

    @classmethod
    def from_arrays(
        cls,
        src: ArrayLike,
        dst: ArrayLike,
        weight: ArrayLike | None = None,
        *,
        directed: bool = False,
    ) -> "Graph":
        """Build a graph from arrays of node names (any numpy-sortable dtype)."""
        src, dst = np.asarray(src), np.asarray(dst)
        if src.ndim != 1 or src.shape != dst.shape:
            raise ValueError("src and dst must be 1-d arrays of the same length")
        dtype = np.result_type(src, dst)
        if dtype.kind in "iu":
            wide = dtype if dtype in _RUST_ID_DTYPES else np.dtype(np.int64)
            names, src, dst = _core.intern_ids(
                np.ascontiguousarray(src, wide), np.ascontiguousarray(dst, wide)
            )
            names = names.astype(dtype, copy=False)
        else:
            names, inverse = np.unique(np.concatenate([src, dst]), return_inverse=True)
            src, dst = inverse[: len(src)], inverse[len(src) :]
        graph = cls.__new__(cls)
        graph._init(names, src, dst, weight, directed)
        return graph

    @classmethod
    def from_file(
        cls,
        path: str | PathLike[str],
        *,
        directed: bool = False,
        weighted: bool = False,
    ) -> "Graph":
        """Read a whitespace-separated edge list (gzip if the name ends in .gz).

        Lines starting with '#' are skipped. Node names are kept as strings.
        """
        names, src, dst, weight = _core.read_edge_list(path, weighted)
        graph = cls.__new__(cls)
        graph._init(np.array(names, dtype=object), src, dst, weight, directed)
        return graph

    @classmethod
    def load(cls, path: str | PathLike[str]) -> "Graph":
        core, raw_names, directed = _core.load_graph(os.fspath(path))
        graph = cls.__new__(cls)
        names = (
            np.array(raw_names, dtype=object)
            if isinstance(raw_names, list)
            else raw_names
        )
        graph._wrap(core, names, directed)
        return graph

    def save(self, path: str | PathLike[str]) -> None:
        names, path = self.node_names, os.fspath(path)
        if names.dtype.kind in "iu" and np.can_cast(names.dtype, np.int64):
            self._core.save(path, self.directed, int_names=names.astype(np.int64))
        elif all(type(x) is str for x in names):
            self._core.save(path, self.directed, str_names=names.tolist())
        elif all(type(x) is int and -(2**63) <= x < 2**63 for x in names):
            ints = np.array(names.tolist(), dtype=np.int64)
            self._core.save(path, self.directed, int_names=ints)
        else:
            raise TypeError(
                "only graphs whose node names are all str or all int64 can be saved"
            )

    def _init(
        self,
        names: NDArray[Any],
        src: ArrayLike,
        dst: ArrayLike,
        weight: ArrayLike | None,
        directed: bool,
    ) -> None:
        core = _core.Graph(
            np.ascontiguousarray(src, dtype=np.uint32),
            np.ascontiguousarray(dst, dtype=np.uint32),
            None if weight is None else np.ascontiguousarray(weight, dtype=np.float32),
            len(names),
            directed,
        )
        self._wrap(core, names[core.order], directed)

    def _wrap(
        self, core: _core.Graph, node_names: NDArray[Any], directed: bool
    ) -> None:
        self._core = core
        self.node_names = node_names
        self.weighted = core.weighted
        self.directed = directed
        self._samplers: dict[tuple[float, float, bool, float], _core.Sampler] = {}

    @property
    def indptr(self) -> NDArray[np.uint64]:
        return self._core.indptr

    @property
    def indices(self) -> NDArray[np.uint32]:
        return self._core.indices

    @property
    def weights(self) -> NDArray[np.float32] | None:
        return self._core.weights

    def sampler(
        self, p: float, q: float, extend: bool = False, gamma: float = 0.0
    ) -> _core.Sampler:
        """Walk sampler for these parameters, built once and cached.

        The walk mode (first order, precomputed 2nd-order tables, or rejection
        sampling) is chosen automatically from p, q and the graph's size.
        """
        key = (float(p), float(q), bool(extend), float(gamma))
        if key not in self._samplers:
            self._samplers[key] = self._core.sampler(*key)
        return self._samplers[key]

    def generate_random_walk(
        self,
        walk_length: int,
        p: float,
        q: float,
        source_node_id: int,
        *,
        extend: bool = False,
        gamma: float = 0.0,
        rng_state: NDArray[np.uint64] | None = None,
    ) -> list[Any]:
        """Returns random walk starting from the provided source node id.

        Parameters
        ----------
        walk_length: int
            Length of the random walk to be computed
        p: float = 1.0
            The higher the value, the lower the probability to return to
            the previous node during a walk.
        q: float = 1.0
            The higher the value, the lower the probability to return to
            a node connected to a previous node during a walk.
        source_node_id: int
            The node ID from which to start the random walk.
        extend: bool = False
            Use node2vec+ biases (Liu et al. 2023) for weighted graphs.
        gamma: float = 0.0
            node2vec+ noise threshold: mean + gamma * std of a node's edge weights.
        rng_state: Optional[np.ndarray] = None
            xoshiro256++ state from `fn2v.rng.new_state`. Defaults to a per-thread
            state seeded from OS entropy.

        Returns
        ----------
        List of the node names on the walk.
        """
        s = thread_state() if rng_state is None else rng_state
        walk = self.sampler(p, q, extend, gamma).walk(source_node_id, walk_length, s)
        return self.node_names[walk].tolist()
