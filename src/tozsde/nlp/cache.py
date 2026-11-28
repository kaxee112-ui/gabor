"""Pontszám-gyorsítótár: egy adott modell egy adott szöveget csak egyszer pontoz.

Kulcs: sha256(modellnév + szöveg). A modellnév (`SentimentModel.name`) a
beállításokat is tartalmazza, így pl. VADER pénzügyi szótárral és anélkül
külön cache-t kap, nem keverednek.

Formátum: pickle a data_cache/ mappában (mint a DataCache). Csak saját,
helyben készült fájlt tegyél oda.
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .base import SentimentModel


class CachedSentimentModel(SentimentModel):
    def __init__(self, model: SentimentModel, cache_dir: str | Path):
        self.model = model
        self.name = model.name
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in model.name)
        self.path = Path(cache_dir) / f"sentiment_{safe}.pkl"
        self._scores: dict[str, float] | None = None
        self.hits = 0
        self.misses = 0

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.name}\x00{text}".encode("utf-8")).hexdigest()

    def _load(self) -> dict[str, float]:
        if self._scores is None:
            self._scores = dict(pd.read_pickle(self.path)) if self.path.exists() else {}
        return self._scores

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        pd.to_pickle(self._scores, tmp)
        tmp.replace(self.path)  # atomikus csere

    def score(self, texts: Sequence[str]) -> np.ndarray:
        store = self._load()
        texts = [t or "" for t in texts]
        keys = [self._key(t) for t in texts]
        missing = {k: t for k, t in zip(keys, texts) if k not in store}  # egyedi, sorrendtartó
        self.misses += len(missing)
        self.hits += len(keys) - sum(1 for k in keys if k in missing)
        if missing:
            new = self.model.score(list(missing.values()))
            store.update({k: float(v) for k, v in zip(missing, new)})
            self._save()
        return np.array([store[k] for k in keys], dtype=float)
