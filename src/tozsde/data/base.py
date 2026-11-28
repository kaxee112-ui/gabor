"""Adatforrás-interfészek. A konkrét implementációk (yfinance, Alpha Vantage)
a következő lépésben készülnek, de mind ezt a szerződést teljesítik.

Szerződés (minden implementációra kötelező):
    * Az index tz-aware DatetimeIndex, a config `data.timezone` zónájára normalizálva.
    * Az index szigorúan növekvő, duplikátum nélkül.
    * Árfolyamnál a bar időbélyege a bar ZÁRÁSÁT jelenti (ekkortól ismert az adat).
    * Hírnél a `published_at` a tényleges publikálás ideje, nem a letöltésé.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]
NEWS_COLUMNS = ["published_at", "ticker", "headline", "summary", "source", "url"]


class PriceProvider(ABC):
    """OHLCV árfolyam-forrás."""

    @abstractmethod
    def get_prices(self, ticker: str, start: str, end: str | None = None,
                   interval: str = "1d") -> pd.DataFrame:
        """DataFrame PRICE_COLUMNS oszlopokkal, tz-aware DatetimeIndex-szel."""


class NewsProvider(ABC):
    """Hírforrás."""

    @abstractmethod
    def get_news(self, ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
        """DataFrame NEWS_COLUMNS oszlopokkal; `published_at` tz-aware, növekvő."""
