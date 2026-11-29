"""Egyszerű, kevés paraméteres stratégiák.

SentimentStrategy: a napi hír-hangulat (sentiment_ewm) a saját közelmúltjához
képest szokatlanul pozitív -> long. Abszolút küszöb helyett z-pontszám, mert a
modellek (VADER, FinBERT) és a tickerek "alapszintje" eltér.

AlwaysLong: viszonyítási alap ugyanazokkal a súly-, költség- és kockázati
szabályokkal. Ha a hangulat-stratégia ezt költségek után nem veri, a
hangulatjelnek nincs hozzáadott értéke.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .engine import Strategy


class AlwaysLong(Strategy):
    """Mindig long (vásárolj és tarts, a közös méretezési szabályokkal)."""

    @property
    def name(self) -> str:
        return "Mindig long"

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=data.index)


@dataclass
class SentimentStrategy(Strategy):
    """Long, ha a hangulat z-pontszáma > entry_z; kilép, ha < exit_z (hiszterézis,
    hogy kevesebb legyen a ki-be kereskedés és a költség).

    z = (sentiment_ewm - gördülő átlag) / gördülő szórás, a `lookback` napos
    múltból (a mai érték a 15:30-as döntéskor már ismert, a végrehajtás holnap).

    Megbízhatatlan napon (sentiment_reliable hamis, vagy a hírszám a
    `min_news_count` alatt, vagy a szokásos (news_baseline) `min_news_ratio`-szorosa
    alatt) a stratégia nem cselekszik: tartja az előző állapotát. Így a
    hiányos hírnapok (pl. 2026. aug. 11-31, Finnhub) nem adnak hamis jelet.
    Hírlefedettség előtt (NaN) nincs pozíció.
    """
    lookback: int = 60
    min_periods: int = 20
    entry_z: float = 0.5
    exit_z: float = 0.0
    long_only: bool = True
    min_news_count: int = 0
    min_news_ratio: float = 0.0
    column: str = "sentiment_ewm"

    @property
    def name(self) -> str:
        return "Hír-hangulat"

    def zscore(self, data: pd.DataFrame) -> pd.Series:
        s = data[self.column].astype(float)
        roll = s.rolling(self.lookback, min_periods=self.min_periods)
        sd = roll.std()
        return (s - roll.mean()) / sd.where(sd > 0)

    def reliable(self, data: pd.DataFrame) -> pd.Series:
        ok = data[self.column].notna()
        if "sentiment_reliable" in data.columns:
            ok &= data["sentiment_reliable"].fillna(False).astype(bool)
        if "news_count" in data.columns:
            n = data["news_count"]
            ok &= n.fillna(0) >= max(self.min_news_count, 1)
            if self.min_news_ratio > 0 and "news_baseline" in data.columns:
                base = data["news_baseline"]
                ok &= ~(base.notna() & (n < self.min_news_ratio * base))
        return ok

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        if self.column not in data.columns:
            raise KeyError(f"Hiányzik a '{self.column}' oszlop; előbb build_sentiment_features() kell.")
        z = self.zscore(data).to_numpy()
        ok = self.reliable(data).to_numpy()
        covered = data[self.column].notna().to_numpy()
        out = np.zeros(len(data))
        state = 0
        for i in range(len(data)):
            if not covered[i]:
                state = 0
            elif ok[i] and not np.isnan(z[i]):
                if state == 0:
                    if z[i] > self.entry_z:
                        state = 1
                    elif not self.long_only and z[i] < -self.entry_z:
                        state = -1
                elif state == 1 and z[i] < self.exit_z:
                    state = -1 if (not self.long_only and z[i] < -self.entry_z) else 0
                elif state == -1 and z[i] > -self.exit_z:
                    state = 1 if z[i] > self.entry_z else 0
            # megbízhatatlan napon: az előző állapot marad
            out[i] = state
        return pd.Series(out, index=data.index)
