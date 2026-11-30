"""Providerek létrehozása a config/settings.yaml alapján."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..config import PROJECT_ROOT
from .cache import DataCache
from .finnhub import FREE_HISTORY, FinnhubNewsProvider
from .yfinance_provider import YFinancePriceProvider

NEWS_PROVIDERS = ("finnhub",)


def _cache(cfg: dict[str, Any]) -> DataCache:
    d = Path(cfg["data"].get("cache_dir", "data_cache"))
    return DataCache(d if d.is_absolute() else PROJECT_ROOT / d)


def price_provider_from_config(cfg: dict[str, Any]) -> YFinancePriceProvider:
    d = cfg["data"]
    return YFinancePriceProvider(
        timezone=d["timezone"],
        exchange_timezone=d.get("exchange_timezone", d["timezone"]),
        market_close=d.get("market_close", "16:00"),
        cache=_cache(cfg),
        cache_ttl=d.get("price_cache_ttl", "12h"),
    )


def news_provider_from_config(cfg: dict[str, Any], provider: str | None = None) -> FinnhubNewsProvider:
    """A `data.news.provider` (vagy a megadott `provider`) szerinti hírforrás."""
    d = cfg["data"]
    n = d.get("news", {})
    name = (provider or n.get("provider", "finnhub")).lower()
    if name == "finnhub":
        f = n.get("finnhub", {})
        return FinnhubNewsProvider(
            timezone=d["timezone"], cache=_cache(cfg),
            cache_ttl=n.get("cache_ttl", "24h"),
            chunk_days=f.get("chunk_days", 7),
            split_threshold=f.get("split_threshold", 200),
            request_pause=f.get("request_pause", 1.1),
        )
    raise ValueError(f"Ismeretlen hírforrás: {name!r}. Lehetséges: {', '.join(NEWS_PROVIDERS)}")


def default_news_start(cfg: dict[str, Any]) -> str:
    """`data.news.start`, vagy ha null: ma - 365 nap (Finnhub ingyenes határa)."""
    start = cfg["data"].get("news", {}).get("start")
    if start:
        return str(start)
    return (pd.Timestamp.now(tz=cfg["data"]["timezone"]) - FREE_HISTORY).strftime("%Y-%m-%d")
