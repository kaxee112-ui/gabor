"""Adatgyűjtő modul tesztjei. Hálózat nélkül futnak: a yfinance-t és az
Alpha Vantage-et lecseréljük mintaadatra."""
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from tozsde.config import get_secret
from tozsde.data import (NEWS_COLUMNS, PRICE_COLUMNS, AlphaVantageError,
                         AlphaVantageNewsProvider, DataCache, RateLimitError,
                         YFinancePriceProvider)
from tozsde.data.cache import is_closed_period

FIXTURES = Path(__file__).parent / "fixtures"
NY = "America/New_York"


# ---------------------------------------------------------------- yfinance --
def _raw_daily(days=("2024-01-12", "2024-01-16", "2024-01-17")):
    idx = pd.DatetimeIndex(pd.to_datetime(list(days))).tz_localize(NY)
    n = len(idx)
    return pd.DataFrame({
        "Open": [100.0 + i for i in range(n)], "High": [102.0 + i for i in range(n)],
        "Low": [99.0 + i for i in range(n)], "Close": [101.0 + i for i in range(n)],
        "Adj Close": [100.5 + i for i in range(n)], "Volume": [1e6] * n,
    }, index=idx)


class FakeHistory:
    def __init__(self, df):
        self.df, self.calls = df, []

    def __call__(self, ticker, start, end, interval):
        self.calls.append((ticker, start, end, interval))
        return self.df


def test_daily_bar_stamped_at_market_close():
    p = YFinancePriceProvider(history_fn=FakeHistory(_raw_daily()))
    df = p.get_prices("AAPL", "2024-01-12", "2024-01-17")
    assert list(df.columns) == PRICE_COLUMNS
    assert str(df.index.tz) == NY
    assert df.index[0] == pd.Timestamp("2024-01-12 16:00", tz=NY)
    assert df.index.is_monotonic_increasing and df.index.is_unique


def test_yf_end_is_inclusive():
    fake = FakeHistory(_raw_daily())
    YFinancePriceProvider(history_fn=fake).get_prices("AAPL", "2024-01-12", "2024-01-17")
    assert fake.calls[0][2] == "2024-01-18"  # yfinance end kizáró


def test_unfinished_bar_is_dropped():
    p = YFinancePriceProvider()
    now = pd.Timestamp("2024-01-17 11:00", tz=NY)  # nap közben, zárás előtt
    df = p.normalize(_raw_daily(), "1d", now=now)
    assert df.index[-1] == pd.Timestamp("2024-01-16 16:00", tz=NY)


def test_output_timezone_conversion():
    p = YFinancePriceProvider(timezone="UTC")
    df = p.normalize(_raw_daily(), "1d")
    assert df.index[0] == pd.Timestamp("2024-01-12 21:00", tz="UTC")


def test_intraday_bar_stamped_at_end():
    idx = pd.DatetimeIndex(["2024-01-12 09:30", "2024-01-12 09:35"]).tz_localize(NY)
    raw = _raw_daily(("2024-01-12", "2024-01-13")).set_axis(idx)
    df = YFinancePriceProvider().normalize(raw, "5m")
    assert df.index[0] == pd.Timestamp("2024-01-12 09:35", tz=NY)


def test_price_cache_avoids_second_download(tmp_path):
    fake = FakeHistory(_raw_daily())
    p = YFinancePriceProvider(cache=DataCache(tmp_path), history_fn=fake)
    a = p.get_prices("AAPL", "2024-01-12", "2024-01-17")
    b = p.get_prices("AAPL", "2024-01-12", "2024-01-17")
    assert len(fake.calls) == 1
    pd.testing.assert_frame_equal(a, b)
    assert str(b.index.tz) == NY


def test_empty_price_raises():
    p = YFinancePriceProvider(history_fn=FakeHistory(pd.DataFrame()))
    with pytest.raises(ValueError):
        p.get_prices("XXXX", "2024-01-01", "2024-01-31")


# ----------------------------------------------------------- Alpha Vantage --
class FakeResp:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, *payloads):
        self.payloads, self.calls = list(payloads), []

    def get(self, url, params, timeout):
        self.calls.append(dict(params))
        return FakeResp(self.payloads.pop(0))


def _sample():
    return json.loads((FIXTURES / "av_news_sample.json").read_text(encoding="utf-8"))


def _av(session, **kw):
    return AlphaVantageNewsProvider(api_key="TEST", session=session, request_pause=0, **kw)


def test_news_parsing_columns_order_and_timezone():
    df = _av(FakeSession(_sample())).get_news("AAPL", "2024-01-15", "2024-01-15")
    assert list(df.columns[:len(NEWS_COLUMNS)]) == NEWS_COLUMNS
    assert str(df["published_at"].dt.tz) == NY
    assert df["published_at"].is_monotonic_increasing
    assert df["url"].is_unique                       # duplikátum kiszűrve
    assert df["published_at"].iloc[0] == pd.Timestamp("2024-01-15 08:00", tz=NY)


def test_news_source_timezone_is_respected():
    df = _av(FakeSession(_sample()), source_timezone="UTC").get_news("AAPL", "2024-01-15", "2024-01-15")
    # 14:30 UTC = 09:30 New York
    assert pd.Timestamp("2024-01-15 09:30", tz=NY) in set(df["published_at"])


def test_min_relevance_filter():
    df = _av(FakeSession(_sample()), min_relevance=0.1).get_news("AAPL", "2024-01-15", "2024-01-15")
    assert "https://example.com/a2" not in set(df["url"])
    assert len(df) == 2


def test_request_params_and_time_window():
    s = FakeSession(_sample())
    _av(s).get_news("AAPL", "2024-01-15", "2024-01-15")
    q = s.calls[0]
    assert q["function"] == "NEWS_SENTIMENT" and q["tickers"] == "AAPL"
    assert q["time_from"] == "20240115T0000" and q["time_to"] == "20240115T2359"
    assert q["sort"] == "EARLIEST"


@pytest.mark.parametrize("payload, exc", [
    ({"Information": "We have detected your API key ... 25 requests per day."}, RateLimitError),
    ({"Note": "Thank you for using Alpha Vantage! Our standard API rate limit is ..."}, RateLimitError),
    ({"Error Message": "Invalid API call."}, AlphaVantageError),
])
def test_error_payloads_raise_and_are_not_cached(tmp_path, payload, exc):
    cache = DataCache(tmp_path)
    with pytest.raises(exc):
        _av(FakeSession(payload), cache=cache).get_news("AAPL", "2024-01-15", "2024-01-15")
    assert not list(tmp_path.glob("*.pkl"))


def test_news_cache_saves_quota(tmp_path):
    s = FakeSession(_sample())
    p = _av(s, cache=DataCache(tmp_path))
    a = p.get_news("AAPL", "2024-01-15", "2024-01-15")
    b = p.get_news("AAPL", "2024-01-15", "2024-01-15")
    assert len(s.calls) == 1 and p.requests_made == 1
    pd.testing.assert_frame_equal(a, b)


def test_pagination_stops_on_short_page():
    page1 = _sample()
    page2 = {"feed": [dict(page1["feed"][0], url="https://example.com/late",
                           time_published="20240115T190000")]}
    s = FakeSession(page1, page2)
    df = _av(s, limit=4).get_news("AAPL", "2024-01-15", "2024-01-15")
    assert len(s.calls) == 2
    assert s.calls[1]["time_from"] == "20240115T0800"  # utolsó elem ideje (EARLIEST sorrend)
    assert "https://example.com/late" in set(df["url"])


def test_api_key_never_in_cache_key():
    k = DataCache.make_key("news_av", ticker="AAPL", start="2024-01-01")
    assert "TEST" not in k


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.setattr("tozsde.data.alphavantage.get_secret", lambda name: None)
    with pytest.raises(AlphaVantageError, match="ALPHAVANTAGE_API_KEY"):
        AlphaVantageNewsProvider(session=FakeSession()).get_news("AAPL", "2024-01-15")


def test_empty_feed_gives_empty_frame():
    df = _av(FakeSession({"items": "0", "feed": []})).get_news("AAPL", "2024-01-15", "2024-01-15")
    assert df.empty and str(df["published_at"].dt.tz) == NY


# -------------------------------------------------------------- config/env --
def test_get_secret_reads_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("TOZSDE_TEST_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("TOZSDE_TEST_KEY=abc123\n", encoding="utf-8")
    try:
        assert get_secret("TOZSDE_TEST_KEY", env_file=env) == "abc123"
    finally:
        os.environ.pop("TOZSDE_TEST_KEY", None)


def test_env_var_wins_over_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv("TOZSDE_TEST_KEY", "from_shell")
    env = tmp_path / ".env"
    env.write_text("TOZSDE_TEST_KEY=from_file\n", encoding="utf-8")
    assert get_secret("TOZSDE_TEST_KEY", env_file=env) == "from_shell"


def test_is_closed_period():
    assert is_closed_period("2020-01-01", NY)
    assert not is_closed_period(None, NY)


def test_env_file_with_bom_is_read(tmp_path, monkeypatch):
    monkeypatch.delenv("TOZSDE_BOM_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_bytes("TOZSDE_BOM_KEY=xyz\n".encode("utf-8-sig"))
    try:
        assert get_secret("TOZSDE_BOM_KEY", env_file=env) == "xyz"
    finally:
        os.environ.pop("TOZSDE_BOM_KEY", None)
