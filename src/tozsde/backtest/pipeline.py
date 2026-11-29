"""Adat előkészítése a backtesthez: árfolyam + napi hír-hangulat tickerenként."""
from __future__ import annotations

from typing import Any

import pandas as pd

from ..data import default_news_start, news_provider_from_config, price_provider_from_config
from ..nlp import build_sentiment_features
from ..nlp.base import SentimentModel


def load_sentiment_data(cfg: dict[str, Any], tickers: list[str], model: SentimentModel,
                        news_start: str | None = None, prefix: str = "[backtest]"
                        ) -> tuple[dict[str, pd.DataFrame], pd.Timestamp | None]:
    """Tickerenként az árfolyam (a hírek előtt `backtest.warmup_days` nappal kezdve,
    bemelegítésnek) és a hangulat-oszlopok. Egy ticker hibája nem állítja le a többit.

    Visszaad: (adat, közös kezdőnap), ahol a kezdőnap az, amikortól MINDEN tickernek
    van hírlefedettsége (None, ha valamelyiknek nincs).
    """
    d = cfg["data"]
    prices_p = price_provider_from_config(cfg)
    news_p = news_provider_from_config(cfg)
    news_start = news_start or default_news_start(cfg)
    warmup = int(cfg.get("backtest", {}).get("warmup_days", 200))
    price_start = (pd.Timestamp(news_start) - pd.Timedelta(days=warmup)).strftime("%Y-%m-%d")
    min_hist = cfg.get("backtest", {}).get("min_history_days", 10)

    data: dict[str, pd.DataFrame] = {}
    for t in tickers:
        try:
            prices = prices_p.get_prices(t, price_start, d.get("end"), d.get("interval", "1d"))
            if min_hist is not None and len(prices):
                first = prices.index.min()
                limit = pd.Timestamp(price_start, tz=first.tz) + pd.Timedelta(days=int(min_hist))
                if first > limit:
                    print(f"{prefix} {t}: rövid tőzsdei múlt (árfolyam csak {first.date()} óta, "
                          f"kellene {price_start} óta), a közös backtestből kimarad.")
                    continue
            news = news_p.get_news(t, news_start, d.get("end"))
            data[t] = build_sentiment_features(prices, news, model, cfg)
        except Exception as e:  # noqa: BLE001
            print(f"{prefix} {t}: HIBA, kihagyva: {e}")
    if not data:
        return data, None
    starts = [df.index[df["news_count"].notna()].min() for df in data.values()]
    if any(pd.isna(s) for s in starts):
        print(f"{prefix} Valamelyik tickernek nincs hírlefedettsége.")
        return data, None
    return data, max(starts)
