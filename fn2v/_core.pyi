from os import PathLike
from typing import Any, TypeAlias, final

import numpy as np
from numpy.typing import NDArray

_Path: TypeAlias = str | PathLike[str]

@final
class Graph:
    def __new__(
        cls,
        src: NDArray[np.uint32],
        dst: NDArray[np.uint32],
        weights: NDArray[np.float32] | None,
        n: int,
        directed: bool,
    ) -> Graph: ...
    @property
    def weighted(self) -> bool: ...
    @property
    def order(self) -> NDArray[np.uint32]: ...
    @property
    def indptr(self) -> NDArray[np.uint64]: ...
    @property
    def indices(self) -> NDArray[np.uint32]: ...
    @property
    def weights(self) -> NDArray[np.float32] | None: ...
    def save(
        self,
        path: _Path,
        directed: bool,
        int_names: NDArray[np.int64] | None = None,
        str_names: list[str] | None = None,
    ) -> None: ...
    def sampler(
        self, p: float, q: float, extend: bool, gamma: float, mode: str | None = None
    ) -> Sampler: ...

@final
class Sampler:
    @property
    def mode(self) -> str: ...
    def walk(
        self, start: int, length: int, state: NDArray[np.uint64]
    ) -> NDArray[np.uint32]: ...
    def train(
        self,
        syn0: NDArray[np.float32],
        syn1neg: NDArray[np.float32],
        states: NDArray[np.uint64],
        *,
        dim: int,
        walk_length: int,
        window: int,
        negative: int,
        ns_exponent: float,
        shared_negatives: bool,
        alpha: float,
        min_alpha: float,
        epochs: int,
        chunk: int,
    ) -> tuple[int, int]: ...

def read_edge_list(
    path: _Path, weighted: bool
) -> tuple[
    list[str], NDArray[np.uint32], NDArray[np.uint32], NDArray[np.float32] | None
]: ...
def intern_ids(
    src: NDArray[np.integer[Any]], dst: NDArray[np.integer[Any]]
) -> tuple[NDArray[np.integer[Any]], NDArray[np.uint32], NDArray[np.uint32]]: ...
def load_graph(path: _Path) -> tuple[Graph, NDArray[np.int64] | list[str], bool]: ...
def init_vectors(
    state: NDArray[np.uint64], out: NDArray[np.float32], dim: int, threads: int
) -> None: ...
def _rng_u64(state: NDArray[np.uint64], count: int) -> NDArray[np.uint64]: ...
def _rng_below(
    state: NDArray[np.uint64], bound: int, count: int
) -> NDArray[np.uint32]: ...
def _rng_f64(state: NDArray[np.uint64], count: int) -> NDArray[np.float64]: ...
def _negatives(
    graph: Graph, exponent: float, state: NDArray[np.uint64], count: int
) -> NDArray[np.uint32]: ...
