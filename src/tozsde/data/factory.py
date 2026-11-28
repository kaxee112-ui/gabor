"""Providerek létrehozása a config/settings.yaml alapján."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT
from .alphavantage import AlphaVantageNewsProvider
from .cache import DataCache
from .yfinance_provider import YFinancePriceProvider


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


def news_provider_from_config(cfg: dict[str, Any]) -> AlphaVantageNewsProvider:
    d = cfg["data"]
    n = d.get("news", {})
    return AlphaVantageNewsProvider(
        timezone=d["timezone"],
        source_timezone=n.get("source_timezone", "America/New_York"),
        cache=_cache(cfg),
        cache_ttl=n.get("cache_ttl", "24h"),
        limit=n.get("limit", 1000),
        max_pages=n.get("max_pages", 3),
        min_relevance=n.get("min_relevance", 0.0),
        request_pause=n.get("request_pause", 1.5),
    )
