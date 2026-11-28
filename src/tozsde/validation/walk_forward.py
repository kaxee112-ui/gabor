"""Walk-forward felosztás.

Elv: a paramétereket MINDIG csak a train ablakon választjuk, és a soron
következő, még nem látott test ablakon mérünk. A végső teljesítmény az
összefűzött out-of-sample szakaszok eredménye, nem a legjobb in-sample futás.
Shuffle-t idősoron soha nem használunk.
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np


def walk_forward_splits(n_samples: int, train_size: int, test_size: int,
                        gap: int = 0, expanding: bool = False
                        ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(train_idx, test_idx) párok időrendben, átfedés nélküli test ablakokkal.

    expanding=False: gördülő (fix hosszú) train ablak;
    expanding=True: bővülő train ablak (mint a sklearn TimeSeriesSplit).
    gap: train vége és test eleje közötti kihagyás, szivárgás ellen.
    """
    start = 0
    while True:
        train_end = start + train_size
        test_start = train_end + gap
        test_end = test_start + test_size
        if test_end > n_samples:
            break
        train_from = 0 if expanding else start
        yield np.arange(train_from, train_end), np.arange(test_start, test_end)
        start += test_size
