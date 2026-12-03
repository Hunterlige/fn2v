from collections.abc import Hashable, Iterable
from functools import cached_property
from os import PathLike
from typing import Any

import numpy as np
from numpy.typing import NDArray

_Path = str | PathLike[str]


class KeyedVectors:
    """Node embeddings: `vectors[i]` is the embedding of `index_to_key[i]`."""

    def __init__(
        self, index_to_key: Iterable[Any], vectors: NDArray[np.float32]
    ) -> None:
        self.index_to_key = list(index_to_key)
        self.vectors = vectors

    @cached_property
    def key_to_index(self) -> dict[Any, int]:
        return {k: i for i, k in enumerate(self.index_to_key)}

    def __getitem__(self, key: Hashable) -> NDArray[np.float32]:
        return self.vectors[self.key_to_index[key]]

    get_vector = __getitem__

    def __contains__(self, key: object) -> bool:
        return key in self.key_to_index

    def __len__(self) -> int:
        return len(self.index_to_key)

    def most_similar(self, key: Hashable, topn: int = 10) -> list[tuple[Any, float]]:
        unit = self.vectors / np.linalg.norm(self.vectors, axis=1, keepdims=True)
        i = self.key_to_index[key]
        sim = unit @ unit[i]
        sim[i] = -np.inf
        best = np.argsort(-sim)[:topn]
        return [(self.index_to_key[j], float(sim[j])) for j in best]

    def save(self, path: _Path) -> None:
        """Save as .npz with arrays `names` and `vectors`, at exactly `path`."""
        with open(path, "wb") as f:
            np.savez(f, names=np.asarray(self.index_to_key), vectors=self.vectors)

    @classmethod
    def load(cls, path: _Path) -> "KeyedVectors":
        with np.load(path, allow_pickle=False) as data:
            return cls(data["names"].tolist(), data["vectors"])

    def save_word2vec_format(self, path: _Path) -> None:
        """Text format readable by gensim's `KeyedVectors.load_word2vec_format`."""
        with open(path, "w") as f:
            f.write(f"{len(self)} {self.vectors.shape[1]}\n")
            f.writelines(
                f"{key} {' '.join(map(repr, vec.tolist()))}\n"
                for key, vec in zip(self.index_to_key, self.vectors)
            )
