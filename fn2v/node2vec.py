import math
import os
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._core import init_vectors
from .graph import Graph
from .keyed_vectors import KeyedVectors
from .rng import INIT_STREAM, ThreadRng, new_state, new_states


class Node2Vec:
    def __init__(
        self,
        graph: Graph,
        dim: int,
        walk_length: int,
        window: int,
        p: float = 1.0,
        q: float = 1.0,
        workers: int = 1,
        batch_walks: int | None = None,
        use_skipgram: bool = True,
        seed: int | None = None,
        *,
        negative: int = 5,
        ns_exponent: float = 0.75,
        shared_negatives: bool = True,
        alpha: float = 0.025,
        min_alpha: float = 0.0001,
        extend: bool = False,
        gamma: float = 0.0,
    ) -> None:
        """Create a new instance of Node2Vec.

        Parameters
        ---------------------------
        graph: Graph
            Graph object whose nodes are to be embedded.
        dim: int
            The dimensionality of the embedding
        walk_length: int
            Length of the random walk to be computed
        window: int
            Half the context: the nodes up to `window` positions before and after
            a node are its context.
        p: float = 1.0
            The higher the value, the lower the probability to return to
            the previous node during a walk.
        q: float = 1.0
            The higher the value, the lower the probability to return to
            a node connected to a previous node during a walk.
        workers: int = 1
            Number of training threads; -1 uses all cores. Threads update the
            embeddings without locks (Hogwild).
        batch_walks: Optional[int] = None
            Walks a thread takes from the shared queue at a time.
        use_skipgram: bool = True
            Only skip-gram is implemented; False raises NotImplementedError.
        seed: Optional[int] = None
            With a seed and workers=1, training is reproducible.
        negative: int = 5
            Negative samples per (node, context) pair.
        ns_exponent: float = 0.75
            Negatives are drawn with probability proportional to
            weighted_in_degree ** ns_exponent, the graph analogue of word2vec's
            count ** 0.75. 0.0 draws uniformly, as fastnode2vec did.
        shared_negatives: bool = True
            All contexts in a node's window share one draw of negatives, which is
            much faster. False draws new negatives for every (node, context) pair,
            as fastnode2vec did.
        alpha, min_alpha: float
            Learning rate, decayed linearly from alpha to min_alpha.
        extend: bool = False
            Use node2vec+ biases (Liu et al. 2023) for weighted graphs.
        gamma: float = 0.0
            node2vec+ noise threshold: mean + gamma * std of a node's edge weights.
        """
        if not use_skipgram:
            raise NotImplementedError("only skip-gram is implemented")
        if min(dim, walk_length, window) < 1 or negative < 0:
            raise ValueError("dim, walk_length and window must be positive")
        if not math.isfinite(ns_exponent):
            raise ValueError("ns_exponent must be finite")
        self.graph = graph
        self.walk_length = walk_length
        self.window = window
        self.p = p
        self.q = q
        self.workers = (os.cpu_count() or 1) if workers == -1 else workers
        self.batch_walks = batch_walks or max(1, 10000 // walk_length)
        self.seed = seed
        self.negative = negative
        self.ns_exponent = ns_exponent
        self.shared_negatives = shared_negatives
        self.alpha = alpha
        self.min_alpha = min_alpha
        self.extend = extend
        self.gamma = gamma
        self.sampler = graph.sampler(p, q, extend, gamma)
        self._rng = ThreadRng(seed)

        n = len(graph.node_names)
        self.dim = dim
        self._syn0 = _padded_zeros(n, dim)
        self._syn1neg = _padded_zeros(n, dim)
        init_state = new_state(None if seed is None else [seed, INIT_STREAM])
        init_vectors(init_state, self._syn0, dim, self.workers)
        self.wv = KeyedVectors(graph.node_names, self._syn0[:, :dim])

    @property
    def syn1neg(self) -> NDArray[np.float32]:
        return self._syn1neg[:, : self.dim]

    def train(self, epochs: int, *, verbose: bool = True) -> dict[str, int]:
        """Train the model and compute the node embedding.

        Parameters
        --------------------
        epochs: int
            Number of walks per node.
        verbose: bool = True
            Kept for compatibility; training shows no progress bar.

        Returns
        -------
        dict
            Work counters: walks generated and tokens trained on.
        """
        # Fresh streams per call, so a seeded train() replays exactly when workers=1.
        states = new_states(self.seed, self.workers + 1)
        self._rng = ThreadRng(self.seed)
        walks, tokens = self.sampler.train(
            self._syn0,
            self._syn1neg,
            states,
            dim=self.dim,
            walk_length=self.walk_length,
            window=self.window,
            negative=self.negative,
            ns_exponent=self.ns_exponent,
            shared_negatives=self.shared_negatives,
            alpha=self.alpha,
            min_alpha=self.min_alpha,
            epochs=epochs,
            chunk=self.batch_walks,
        )
        return {"walks": walks, "tokens": tokens}

    def generate_random_walk(self, source_node_id: int) -> list[Any]:
        """Returns random walk starting from the provided source node id.

        Parameters
        ----------
        source_node_id: int
            The node ID from which to start the random walk.

        Returns
        ----------
        List of the node names on the walk.
        """
        walk = self.sampler.walk(source_node_id, self.walk_length, self._rng.state())
        return self.graph.node_names[walk].tolist()


_LANES = 16
_PAGE = 16384


# Rows are padded with zeros to a multiple of the kernels' 16 lanes, so they need no scalar tail. Padding
# to whole cache lines measured no faster. The page-aligned base is for sharing with a GPU later.
def _padded_zeros(n: int, dim: int) -> NDArray[np.float32]:
    stride = -(-dim // _LANES) * _LANES
    nbytes = n * stride * 4
    raw = np.zeros(nbytes + _PAGE, dtype=np.uint8)
    offset = -raw.ctypes.data % _PAGE
    return raw[offset : offset + nbytes].view(np.float32).reshape(n, stride)
