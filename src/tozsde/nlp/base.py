"""Sentiment-modell interfész."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np


class SentimentModel(ABC):
    """Szövegekhez [-1, 1] közötti hangulatpontszámot rendel.

    Implementációk (később): VaderModel (gyors, szótáralapú),
    FinBertModel (pénzügyi szövegre tanított transzformer, lassabb).
    """

    @abstractmethod
    def score(self, texts: Sequence[str]) -> np.ndarray:
        """Egy pontszám szövegenként, -1 (negatív) ... +1 (pozitív)."""
