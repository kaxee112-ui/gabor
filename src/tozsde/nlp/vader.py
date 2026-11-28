"""VADER (NLTK) hangulatelemző: gyors, szótáralapú, GPU és nagy függőség nélkül.

A VADER általános (közösségi médiás) szövegre készült, ezért a pénzügyi
szakszavak egy részét nem ismeri (pl. "downgrade", "beats estimates"). Egy
kicsi, kézzel válogatott pénzügyi kiegészítő szótárat adunk hozzá
(`FINANCE_LEXICON`), ami a configban kikapcsolható. Szándékosan rövid: nem
a múltbeli hozamokra hangoltuk (az overfitting lenne), csak a szavak
egyértelmű pénzügyi jelentését pótolja.

A szótár (vader_lexicon) első használatkor automatikusan letöltődik az NLTK
adatkönyvtárba (egyszeri, internet kell hozzá).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .base import SentimentModel

# VADER skála: kb. -4 ... +4. Csak egyértelmű pénzügyi jelentésű szavak.
FINANCE_LEXICON: dict[str, float] = {
    "beat": 1.5, "beats": 1.5, "outperform": 1.8, "outperforms": 1.8,
    "upgrade": 1.8, "upgrades": 1.8, "upgraded": 1.8,
    "bullish": 2.0, "rally": 1.5, "rallies": 1.5, "surge": 1.8, "surges": 1.8,
    "soar": 2.0, "soars": 2.0, "jump": 1.2, "jumps": 1.2,
    "record": 1.0, "dividend": 0.8, "buyback": 1.0, "profit": 1.2, "profits": 1.2,
    "miss": -1.5, "misses": -1.5, "missed": -1.5, "underperform": -1.8,
    "downgrade": -1.8, "downgrades": -1.8, "downgraded": -1.8,
    "bearish": -2.0, "plunge": -2.2, "plunges": -2.2, "tumble": -1.8, "tumbles": -1.8,
    "slump": -1.8, "slumps": -1.8, "selloff": -1.8, "sell-off": -1.8,
    "lawsuit": -1.5, "probe": -1.2, "recall": -1.2, "layoffs": -1.5, "bankruptcy": -3.0,
    "loss": -1.2, "losses": -1.2, "warning": -1.2, "cut": -0.8, "cuts": -0.8,
}


def _analyzer():
    try:
        from nltk.sentiment import SentimentIntensityAnalyzer
    except ImportError as e:  # pragma: no cover - telepítési hiba
        raise ImportError("A VADER-hez az nltk csomag kell: pip install nltk") from e
    try:
        return SentimentIntensityAnalyzer()
    except LookupError:
        import nltk
        if not nltk.download("vader_lexicon", quiet=True):
            raise RuntimeError(
                "Nem sikerült letölteni a VADER szótárat (vader_lexicon). "
                "Kell hozzá internet; kézzel: python -m nltk.downloader vader_lexicon")
        return SentimentIntensityAnalyzer()


class VaderModel(SentimentModel):
    """Pontszám = a VADER `compound` értéke (már eleve -1 ... +1)."""

    def __init__(self, finance_lexicon: bool = True):
        self.finance_lexicon = bool(finance_lexicon)
        self.name = f"vader{'+fin' if self.finance_lexicon else ''}-v1"
        self._sia = None

    def _get(self):
        if self._sia is None:
            sia = _analyzer()
            if self.finance_lexicon:
                sia.lexicon.update(FINANCE_LEXICON)
            self._sia = sia
        return self._sia

    def score(self, texts: Sequence[str]) -> np.ndarray:
        sia = self._get()
        return np.array([sia.polarity_scores(t or "")["compound"] if (t or "").strip() else 0.0
                         for t in texts], dtype=float)
