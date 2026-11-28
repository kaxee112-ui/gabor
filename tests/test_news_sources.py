"""Hírforrás-választás, Finnhub provider és a CLI hibakezelése (hálózat nélkül)."""
import json
from pathlib import Path

import pandas as pd
import pytest

from tozsde.config import load_config
from tozsde.data import (AccessDeniedError, AlphaVantageNewsProvider, DataCache,
                         FinnhubNewsProvider, NEWS_COLUMNS, PremiumEndpointError,
                         RateLimitError, news_provider_from_config)
from tozsde.data import __main__ as cli
from tozsde.data.finnhub import FinnhubAccessError, FinnhubRateLimitError

FIXTURES = Path(__file__).parent / "fixtures"
NY = "America/New_York"
PREMIUM_MSG = {"Information": "Thank you for using Alpha Vantage! This is a premium endpoint. "
                              "You may subscribe to any of the premium plans at "
                              "https://www.alphavantage.co/premium/ to instantly unlock all premium endpoints"}


class FakeResp:
    def __init__(self, payload, status_code=200):
        self.payload, self.status_code = payload, status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params, timeout):
        self.calls.append(dict(params))
        r = self.responses.pop(0) if self.responses else []
        return r if isinstance(r, FakeResp) else FakeResp(r)


def _fh_sample():
    return json.loads((FIXTURES / "finnhub_news_sample.json").read_text(encoding="utf-8"))


def _fh(session, **kw):
    return FinnhubNewsProvider(api_key="TEST", session=session, request_pause=0, **kw)


# ------------------------------------------------------- Alpha Vantage fix --
def test_av_premium_message_is_not_a_rate_limit():
    with pytest.raises(PremiumEndpointError) as ei:
        AlphaVantageNewsProvider.check_payload(PREMIUM_MSG)
    assert isinstance(ei.value, AccessDeniedError)
    assert not isinstance(ei.value, RateLimitError)


def test_av_daily_quota_is_rate_limit():
    msg = {"Information": "We have detected your API key as X and our standard API "
                          "rate limit is 25 requests per day."}
    with pytest.raises(RateLimitError):
        AlphaVantageNewsProvider.check_payload(msg)


# ------------------------------------------------------------------ Finnhub --
def test_finnhub_parse_utc_timestamps():
    df = _fh(FakeSession(_fh_sample())).get_news("AAPL", "2024-01-15", "2024-01-15")
    assert list(df.columns[:len(NEWS_COLUMNS)]) == NEWS_COLUMNS
    assert str(df["published_at"].dt.tz) == NY
    # 1705329000 = 2024-01-15 14:30:00 UTC = 09:30 New York
    assert pd.Timestamp("2024-01-15 09:30", tz=NY) in set(df["published_at"])
    assert df["published_at"].is_monotonic_increasing
    assert df["url"].is_unique
    assert "https://example.com/bad" not in set(df["url"])   # 0 időbélyeg kidobva
    assert "https://example.com/old" not in set(df["url"])   # kéréses ablakon kívül
    assert len(df) == 3


def test_finnhub_windows_cover_range_without_overlap():
    w = list(FinnhubNewsProvider.windows(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-03-10"), 30))
    assert w[0][0] == pd.Timestamp("2024-01-01") and w[-1][1] == pd.Timestamp("2024-03-10")
    for (a0, a1), (b0, _) in zip(w, w[1:]):
        assert b0 == a1 + pd.Timedelta(days=1)
    assert all((b - a).days < 30 for a, b in w)


def test_finnhub_request_params_and_chunking():
    s = FakeSession([], [], [])
    _fh(s, chunk_days=30, split_threshold=1000).get_news("aapl", "2024-01-01", "2024-03-10")
    assert len(s.calls) == 3
    assert s.calls[0] == {"symbol": "AAPL", "from": "2024-01-01", "to": "2024-01-30", "token": "TEST"}


def test_finnhub_http_errors():
    with pytest.raises(FinnhubRateLimitError):
        _fh(FakeSession(FakeResp({}, 429))).get_news("AAPL", "2024-01-15", "2024-01-15")
    with pytest.raises(FinnhubAccessError):
        _fh(FakeSession(FakeResp({}, 401))).get_news("AAPL", "2024-01-15", "2024-01-15")
    with pytest.raises(AccessDeniedError):
        _fh(FakeSession({"error": "You don't have access to this resource."})).get_news(
            "AAPL", "2024-01-15", "2024-01-15")


def test_finnhub_cache_and_no_cache_on_error(tmp_path):
    s = FakeSession(_fh_sample())
    p = _fh(s, cache=DataCache(tmp_path))
    a = p.get_news("AAPL", "2024-01-15", "2024-01-15")
    b = p.get_news("AAPL", "2024-01-15", "2024-01-15")
    assert len(s.calls) == 1
    pd.testing.assert_frame_equal(a, b)

    err_dir = tmp_path / "err"
    with pytest.raises(RateLimitError):
        _fh(FakeSession(FakeResp({}, 429)), cache=DataCache(err_dir)).get_news(
            "AAPL", "2024-01-15", "2024-01-15")
    assert not list(err_dir.glob("*.pkl"))


def test_finnhub_empty_result():
    df = _fh(FakeSession([])).get_news("AAPL", "2024-01-15", "2024-01-15")
    assert df.empty and str(df["published_at"].dt.tz) == NY


def test_finnhub_missing_key(monkeypatch):
    monkeypatch.setattr("tozsde.data.finnhub.get_secret", lambda name: None)
    with pytest.raises(AccessDeniedError, match="FINNHUB_API_KEY"):
        FinnhubNewsProvider(session=FakeSession()).get_news("AAPL", "2024-01-15")


# ---------------------------------------------------------- config / factory --
def test_default_provider_is_finnhub():
    cfg = load_config()
    assert isinstance(news_provider_from_config(cfg), FinnhubNewsProvider)
    assert isinstance(news_provider_from_config(cfg, "alphavantage"), AlphaVantageNewsProvider)
    with pytest.raises(ValueError):
        news_provider_from_config(cfg, "nincs-ilyen")


# ---------------------------------------------------------------------- CLI --
class StubPrices:
    def __init__(self, fail=()):
        self.fail = set(fail)

    def get_prices(self, t, start, end, interval):
        if t in self.fail:
            raise ValueError("nincs adat")
        idx = pd.DatetimeIndex(["2024-01-12 16:00"], tz=NY)
        return pd.DataFrame({"close": [1.0]}, index=idx)


class StubNews:
    def __init__(self, errors):
        self.errors, self.calls, self.requests_made = errors, [], 0

    def get_news(self, t, start, end):
        self.calls.append(t)
        self.requests_made += 1
        if t in self.errors:
            raise self.errors[t]
        return pd.DataFrame({"published_at": pd.DatetimeIndex(["2024-01-15 09:30"], tz=NY)})


def _run_cli(monkeypatch, news, prices=None, tickers=("AAPL", "MSFT", "NVDA")):
    monkeypatch.setattr(cli, "price_provider_from_config", lambda cfg: prices or StubPrices())
    monkeypatch.setattr(cli, "news_provider_from_config", lambda cfg, name=None: news)
    return cli.main(["--tickers", *tickers, "--news-start", "2024-01-01"], cfg=load_config())


def test_cli_one_ticker_error_does_not_stop_others(monkeypatch, capsys):
    from tozsde.data.finnhub import FinnhubError
    news = StubNews({"AAPL": FinnhubError("valami")})
    code = _run_cli(monkeypatch, news)
    assert news.calls == ["AAPL", "MSFT", "NVDA"]
    assert code == 1 and "1 hiba" in capsys.readouterr().out


def test_cli_premium_error_skips_rest_of_source(monkeypatch, capsys):
    news = StubNews({"AAPL": PremiumEndpointError("prémium")})
    code = _run_cli(monkeypatch, news)
    assert news.calls == ["AAPL"]           # a többire ugyanez jönne, nem égetjük a kvótát
    out = capsys.readouterr().out
    assert code == 1 and "kihagyva: MSFT, NVDA" in out


def test_cli_price_error_does_not_stop_others(monkeypatch):
    news = StubNews({})
    code = _run_cli(monkeypatch, news, prices=StubPrices(fail={"AAPL"}))
    assert code == 1 and news.calls == ["AAPL", "MSFT", "NVDA"]


def _item(ts, i):
    return {"category": "company", "datetime": int(ts.timestamp()), "headline": f"h{i}",
            "id": i, "related": "AAPL", "source": "X", "summary": "", "url": f"https://e.com/{i}"}


class CappedFinnhub:
    """Valósághű álszerver: ablakonként legfeljebb `cap` hírt ad, a legfrissebbeket."""

    def __init__(self, items, cap):
        self.items, self.cap, self.calls = items, cap, []

    def get(self, url, params, timeout):
        self.calls.append(dict(params))
        lo = pd.Timestamp(params["from"], tz="UTC")
        hi = pd.Timestamp(params["to"], tz="UTC") + pd.Timedelta(days=1)
        sel = [it for it in self.items if lo.timestamp() <= it["datetime"] < hi.timestamp()]
        sel.sort(key=lambda it: it["datetime"], reverse=True)
        return FakeResp(sel[:self.cap])


def test_finnhub_splits_truncated_windows():
    # 20 nap, napi 10 hír (12:00 UTC-kor), szerver-korlát 50 / lekérés
    days = pd.date_range("2024-01-01 12:00", periods=20, freq="D", tz="UTC")
    items = [_item(d + pd.Timedelta(minutes=k), i * 10 + k)
             for i, d in enumerate(days) for k in range(10)]
    srv = CappedFinnhub(items, cap=50)
    p = FinnhubNewsProvider(api_key="T", session=srv, request_pause=0, timezone="UTC",
                            chunk_days=20, split_threshold=50)
    df = p.get_news("AAPL", "2024-01-01", "2024-01-20")
    assert len(df) == 200                     # semmi nem veszett el
    assert df["published_at"].iloc[0] == days[0]
    assert len(srv.calls) > 1


def test_finnhub_without_split_would_lose_data():
    days = pd.date_range("2024-01-01 12:00", periods=20, freq="D", tz="UTC")
    items = [_item(d + pd.Timedelta(minutes=k), i * 10 + k)
             for i, d in enumerate(days) for k in range(10)]
    p = FinnhubNewsProvider(api_key="T", session=CappedFinnhub(items, cap=50), request_pause=0,
                            timezone="UTC", chunk_days=20, split_threshold=10_000)
    assert len(p.get_news("AAPL", "2024-01-01", "2024-01-20")) == 50  # ez volt a hiba
