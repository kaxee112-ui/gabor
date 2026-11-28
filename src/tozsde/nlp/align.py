"""Hírek időhelyes hozzárendelése az árfolyam-barokhoz.

EZ A RENDSZER LEGKRITIKUSABB PONTJA a look-ahead bias szempontjából.

Szabály: egy t időpontú döntéshez csak olyan hír használható, amelynek
    published_at + min_news_lag <= t
Ezt `pd.merge_asof(direction="backward", allow_exact_matches=...)` biztosítja,
soha nem sima `merge`/`join` dátumra kerekítve.
"""
from __future__ import annotations

import pandas as pd


def align_news_to_bars(bars: pd.DataFrame, news_scores: pd.DataFrame,
                       decision_col: str = "decision_time",
                       min_news_lag: str = "1min") -> pd.DataFrame:
    """Minden barhoz hozzárendeli a döntés pillanatáig ismert hír-hangulatot.

    Paraméterek:
        bars: árfolyam DataFrame, `decision_col` oszloppal (tz-aware).
        news_scores: `published_at` és `sentiment` oszlopokkal (tz-aware).
        min_news_lag: minimális késleltetés publikálás és felhasználás között.

    Visszaad: a `bars` másolata `sentiment` oszloppal (NaN, ha még nem volt hír).

    Implementáció: az NLP modul lépésében, look-ahead tesztekkel együtt.
    """
    raise NotImplementedError("Az NLP modul lépésében készül el.")
