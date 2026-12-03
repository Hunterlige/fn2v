import threading
from itertools import count

import numpy as np

# One cache line on Apple Silicon. Each state gets its own line so threads never share one.
_STATE_WORDS = 128 // 8

# Seeds the initial vectors; worker streams count up from 0, so this one never collides.
INIT_STREAM = 2**32


# xoshiro256++ state for the Rust core, seeded through SeedSequence.
def new_state(entropy=None):
    state = np.zeros(_STATE_WORDS, dtype=np.uint64)
    state[:4] = np.random.SeedSequence(entropy).generate_state(4, dtype=np.uint64)
    return state


def new_states(seed, count):
    entropy = [np.random.SeedSequence().entropy] if seed is None else [seed]
    return np.stack([new_state(entropy + [stream]) for stream in range(count)])


class ThreadRng:
    def __init__(self, seed=None):
        self.seed = seed
        self._local = threading.local()
        self._streams = count()

    def state(self):
        state = getattr(self._local, "state", None)
        if state is None:
            stream = next(self._streams)
            state = new_state(None if self.seed is None else [self.seed, stream])
            self._local.state = state
        return state


_default = ThreadRng()


def thread_state():
    return _default.state()
