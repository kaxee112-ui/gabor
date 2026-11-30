"""Közös oszlopnevek és hibatípusok. Források: yfinance_provider.py, finnhub.py.

Szerződés:
    * Az index tz-aware DatetimeIndex, a config `data.timezone` zónájára normalizálva.
    * Az index szigorúan növekvő, duplikátum nélkül.
    * Árfolyamnál a bar időbélyege a bar ZÁRÁSÁT jelenti (ekkortól ismert az adat).
    * Hírnél a `published_at` a tényleges publikálás ideje, nem a letöltésé.
"""
from __future__ import annotations

PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]
NEWS_COLUMNS = ["published_at", "ticker", "headline", "summary", "source", "url"]


class DataSourceError(RuntimeError):
    """Közös ős minden adatforrás-hibához (a hívó egy helyen elkaphatja)."""


class RateLimitError(DataSourceError):
    """Elfogyott a forrás kvótája (perc- vagy napi limit). Később újrapróbálható."""


class AccessDeniedError(DataSourceError):
    """A kulcs nem jogosult erre a végpontra / adatra (pl. prémium végpont,
    érvénytelen kulcs). Újrapróbálással nem javul."""

