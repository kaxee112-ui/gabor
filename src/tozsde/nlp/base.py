"""Sentiment-modell interfész."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np


class SentimentModel(ABC):
    """Szövegekhez [-1, 1] közötti hangulatpontszámot rendel.

    Implementációk: VaderModel (gyors, szótáralapú, vader.py),
    FinBertModel (pénzügyi szövegre tanított transzformer, lassabb, finbert.py).
    Bármelyik becsomagolható CachedSentimentModel-be (cache.py), hogy egy
    szöveget csak egyszer kelljen pontozni.
    """

    #: A modell + beállításai egyértelmű neve. A cache ezzel különíti el a
    #: különböző modellek (vagy beállítások) pontszámait.
    name: str = "base"

    @abstractmethod
    def score(self, texts: Sequence[str]) -> np.ndarray:
        """Egy pontszám szövegenként, -1 (negatív) ... +1 (pozitív)."""
