"""Összekötés: hírek pontozása -> barokhoz illesztés, a config alapján."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import PROJECT_ROOT
from .align import add_decision_time, daily_sentiment
from .base import SentimentModel
from .cache import CachedSentimentModel
from .quality import flag_news_quality

MODELS = ("vader", "finbert")


def news_text(news: pd.DataFrame, fields: Sequence[str] = ("headline", "summary")) -> pd.Series:
    """A pontozandó szöveg: a megadott mezők, üreseket kihagyva, '. '-tal összefűzve."""
    parts = [news[f].fillna("").astype(str).str.strip() for f in fields if f in news.columns]
    if not parts:
        raise KeyError(f"A hírekben nincs egyik mező sem: {list(fields)}")
    joined = pd.concat(parts, axis=1)
    return joined.apply(lambda r: ". ".join(x.rstrip(".") for x in r if x), axis=1) \
        if len(joined) else pd.Series([], dtype=str, index=news.index)


def score_news(news: pd.DataFrame, model: SentimentModel,
               fields: Sequence[str] = ("headline", "summary")) -> pd.DataFrame:
    """A hírek másolata `sentiment` oszloppal (-1 ... +1)."""
    out = news.copy()
    texts = news_text(news, fields)
    out["sentiment"] = model.score(texts.tolist()) if len(out) else pd.Series(dtype=float)
    return out


def sentiment_model_from_config(cfg: dict[str, Any], model: str | None = None,
                                use_cache: bool | None = None) -> SentimentModel:
    """`nlp.model` szerinti modell, alapból pontszám-cache-sel a data_cache/-ben."""
    n = cfg.get("nlp", {})
    name = (model or n.get("model", "vader")).lower()
    if name == "vader":
        from .vader import VaderModel
        m: SentimentModel = VaderModel(**n.get("vader", {}))
    elif name == "finbert":
        from .finbert import FinBertModel
        m = FinBertModel(**n.get("finbert", {}))
    else:
        raise ValueError(f"Ismeretlen NLP modell: {name!r}. Lehetséges: {', '.join(MODELS)}")
    if use_cache if use_cache is not None else n.get("cache_scores", True):
        d = Path(cfg.get("data", {}).get("cache_dir", "data_cache"))
        m = CachedSentimentModel(m, d if d.is_absolute() else PROJECT_ROOT / d)
    return m


def build_sentiment_features(prices: pd.DataFrame, news: pd.DataFrame,
                             model: SentimentModel, cfg: dict[str, Any]) -> pd.DataFrame:
    """Árfolyam-barok + napi hír-hangulat oszlopok, look-ahead nélkül.

    Visszaad: a `prices` másolata decision_time, news_count, sentiment_mean,
    sentiment_ewm (align.daily_sentiment), valamint news_baseline, news_low,
    news_capped, sentiment_reliable (quality.flag_news_quality) oszlopokkal.
    """
    n = cfg.get("nlp", {})
    d = cfg.get("data", {})
    scored = score_news(news, model, n.get("text_fields", ("headline", "summary")))
    bars = add_decision_time(prices, n.get("decision_time", "15:30"),
                             d.get("exchange_timezone", d.get("timezone", "America/New_York")))
    lag = n.get("min_news_lag", "1min")
    daily = daily_sentiment(bars, scored, min_news_lag=lag,
                            ewm_halflife=n.get("ewm_halflife", 3.0))
    return flag_news_quality(daily, scored, min_news_lag=lag, **n.get("quality", {}))
