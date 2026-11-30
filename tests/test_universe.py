"""A ticker-lista (50 nagy cég + saját részvények) és a rövid múltú papírok kezelése."""
import numpy as np
import pandas as pd

from tozsde.backtest.pipeline import load_sentiment_data
from tozsde.config import is_own, load_config, new_tickers, own_tickers
from tozsde.data.finnhub import finnhub_symbol
from tozsde.nlp import SentimentModel

TZ = "America/New_York"


def test_ticker_list_and_own_tickers():
    cfg = load_config()
    tickers = cfg["data"]["tickers"]
    assert len(tickers) == len(set(tickers)) == 100
    own = own_tickers(cfg)
    assert set(own) == {"TSLA", "SPCX", "RBLX", "NVDA"}
    assert set(own) <= set(tickers)  # minden saját részvény benne van a listában
    assert is_own(cfg, "tsla") and not is_own(cfg, "AAPL")
    assert own_tickers({"data": {}}) == []
    new = new_tickers(cfg)
    assert len(new) == len(set(new)) == 20 and set(new) <= set(tickers)


def test_finnhub_symbol_share_class():
    assert finnhub_symbol("BRK-B") == "BRK.B"
    assert finnhub_symbol("aapl") == "AAPL"


def _bars(start, n):
    idx = (pd.bdate_range(start, periods=n) + pd.Timedelta("16h")).tz_localize(TZ)
    c = 100 + np.cumsum(np.random.default_rng(1).normal(0, 1, n))
    return pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c,
                         "adj_close": c, "volume": 1e6}, index=idx)


def test_short_history_ticker_left_out_of_backtest(monkeypatch, capsys):
    old, new = _bars("2025-01-02", 300), _bars("2025-09-01", 60)  # NEW: friss tőzsdei bevezetés

    def news_for(t):
        idx = (old if t == "OLD" else new).index[-40:].repeat(25) - pd.Timedelta("3h")
        return pd.DataFrame({"published_at": idx, "ticker": t, "headline": "stock beat",
                             "summary": "", "source": "t", "url": ""})

    class P:
        def get_prices(self, t, *a, **k):
            return old if t == "OLD" else new

        def get_news(self, t, *a, **k):
            return news_for(t)

    class Fake(SentimentModel):
        name = "fake"

        def score(self, texts):
            return np.ones(len(texts))

    import tozsde.backtest.pipeline as pl
    monkeypatch.setattr(pl, "price_provider_from_config", lambda cfg: P())
    monkeypatch.setattr(pl, "news_provider_from_config", lambda cfg: P())
    cfg = load_config()
    cfg["nlp"]["cache_scores"] = False
    data, start = load_sentiment_data(cfg, ["OLD", "NEW"], Fake(), news_start="2025-08-01")
    assert list(data) == ["OLD"] and start is not None
    assert "NEW: rövid tőzsdei múlt" in capsys.readouterr().out

    cfg["backtest"]["min_history_days"] = None  # kikapcsolható: akkor benne marad
    data, _ = load_sentiment_data(cfg, ["OLD", "NEW"], Fake(), news_start="2025-08-01")
    assert list(data) == ["OLD", "NEW"]
