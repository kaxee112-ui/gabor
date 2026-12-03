"""A napi jelentés és a növekményes hírtár tesztjei (hálózat nélkül)."""
import math

import numpy as np
import pandas as pd
import pytest

from tozsde.backtest import strategy_from_config
from tozsde.config import load_config
from tozsde.data import NewsStore
from tozsde.nlp import SentimentModel, build_sentiment_features, score_news
from tozsde.report import (build_flags, build_ticker_report, price_indicators, render_html,
                           render_text, report_settings, sentiment_label, sentiment_summary)
from tozsde.report import __main__ as report_cli

NY = "America/New_York"


class FakeModel(SentimentModel):
    name = "fake-v1"

    def score(self, texts):
        return np.array([1.0 if "good" in t else -1.0 if "bad" in t else 0.0 for t in texts])


class FakeNews:
    """Napi 30 hír 10:00-kor, plusz egy esti; minden lekérést naplóz."""

    def __init__(self, bad_from=None):
        self.calls = []
        self.cache = "kikapcsolandó"
        self.bad_from = pd.Timestamp(bad_from) if bad_from else None

    def get_news(self, ticker, start, end=None):
        self.calls.append((start, end))
        days = pd.date_range(start, end or "2025-06-30", freq="D")
        rows = []
        for d in days:
            word = "bad" if self.bad_from is not None and d >= self.bad_from else "good"
            for i in range(30):
                rows.append({"published_at": pd.Timestamp(f"{d.date()} 10:00", tz=NY)
                             + pd.Timedelta(minutes=i), "ticker": ticker,
                             "headline": f"{word} news {d.date()} {i}", "summary": "",
                             "source": "x", "url": f"u/{d.date()}/{i}"})
            rows.append({"published_at": pd.Timestamp(f"{d.date()} 20:00", tz=NY),
                         "ticker": ticker, "headline": f"neutral evening {d.date()}",
                         "summary": "", "source": "x", "url": f"u/{d.date()}/e"})
        return pd.DataFrame(rows)


def _prices(n=300, end="2025-06-27", seed=1, drift=0.0005):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end, periods=n).tz_localize(None) + pd.Timedelta("16h")
    c = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c,
                       "adj_close": c, "volume": 1e6}, index=idx.tz_localize(NY))
    return df


# -- mutatók -------------------------------------------------------------------

def test_trend_and_stops():
    up = _prices(300, drift=0.003)
    p = price_indicators(up, stop_loss_pct=0.05)
    assert p["trend"] == "emelkedő"
    assert p["stop_pct_level"] == pytest.approx(p["close"] * 0.95)
    assert p["stop_atr_level"] < p["close"]
    down = _prices(300, drift=-0.003)
    assert price_indicators(down)["trend"] == "csökkenő"
    assert price_indicators(_prices(30))["trend"] == "kevés adat"


def test_price_indicators_only_use_past():
    """Az utolsó sor utáni adat nem befolyásolhatja az addigi mutatókat."""
    df = _prices(300)
    a = price_indicators(df.iloc[:250])
    b = price_indicators(df.iloc[:250].copy())
    assert a["vol"] == b["vol"] and a["close"] == df["close"].iloc[249]


def test_high_vol_flag():
    df = _prices(300)
    rng = np.random.default_rng(3)
    c = df["close"].to_numpy().copy()
    c[-21:] = c[-22] * np.exp(np.cumsum(rng.normal(0, 0.05, 21)))
    df["close"] = df["adj_close"] = c
    df["high"], df["low"] = c * 1.01, c * 0.99
    assert price_indicators(df)["vol_level"] == "magas"


def test_sentiment_label():
    assert sentiment_label(1.2, 1, -1) == "szokatlanul pozitív"
    assert sentiment_label(-1.5, 1, -1) == "szokatlanul negatív"
    assert sentiment_label(0.1, 1, -1) == "a szokásos körül"
    assert sentiment_label(math.nan, 1, -1) == "nincs elég adat"


# -- hangulat és friss hírek -------------------------------------------------------

def _features(bad_from=None, now="2025-06-28 08:00"):
    cfg = load_config()
    prices = _prices(120)
    news = FakeNews(bad_from).get_news("AAA", "2025-01-01", "2025-06-28")
    news = news[news["published_at"] <= pd.Timestamp(now, tz=NY)]
    feat = build_sentiment_features(prices, news, FakeModel(), cfg)
    scored = score_news(news, FakeModel())
    return cfg, prices, feat, scored


def test_fresh_news_are_after_last_decision_only():
    cfg, _, feat, scored = _features(now="2025-06-28 08:00")
    now = pd.Timestamp("2025-06-28 08:00", tz=NY)
    s = sentiment_summary(feat, scored, strategy_from_config(cfg), now, report_settings(cfg))
    # utolsó bar: péntek 06-27 (döntés 15:30); azóta: péntek esti hír + szombat semmi (10:00 még nincs)
    assert s["fresh_since"] == pd.Timestamp("2025-06-27 15:30", tz=NY)
    assert s["fresh_count"] == 1
    assert s["fresh_label"] == "kevés friss hír"


def test_negative_turn_is_flagged():
    cfg, prices, feat, scored = _features(bad_from="2025-06-25")
    now = pd.Timestamp("2025-06-28 08:00", tz=NY)
    r = build_ticker_report("AAA", _prices(300), feat, scored, strategy_from_config(cfg), now, cfg)
    assert r.sentiment["label"] == "szokatlanul negatív"
    assert any("negatív" in f for f in r.flags)
    assert r.headlines["neg"] and all(h["score"] < 0 for h in r.headlines["neg"])


def test_render_contains_disclaimer_and_tickers():
    cfg, prices, feat, scored = _features()
    now = pd.Timestamp("2025-06-28 08:00", tz=NY)
    r = build_ticker_report("AAA", _prices(300), feat, scored, strategy_from_config(cfg), now, cfg)
    header = {"date": "2025-06-28", "generated": "x", "price_date": "2025-06-27", "model": "fake",
              "note": report_settings(cfg)["backtest_note"], "stop_pct": 0.05, "atr_mult": 2.0,
              "lookback": 60, "change_days": 5, "news_source": "Finnhub"}
    txt, page = render_text([r], header), render_html([r], header)
    assert "nem vételi / eladási jelzés" in txt and "AAA" in txt
    assert "Ez nem vételi vagy eladási jelzés" in page and "<b>AAA</b>" in page
    assert "+9,2%" in page  # a backtest őszinte összefoglalója benne van


def test_build_flags_unreliable():
    price = {"vol_level": "szokásos", "trend": "emelkedő", "from_high": -0.05,
             "vol": 0.2, "chg_1d": 0.001}
    sent = {"label": "a szokásos körül", "fresh_label": "kevés friss hír", "reliable": False}
    f = build_flags(price, sent, report_settings({}))
    assert f == ["kevés vagy hiányos hír, a hangulat most nem megbízható"]


# -- növekményes hírtár -----------------------------------------------------------

def test_news_store_downloads_only_new_days(tmp_path):
    prov = FakeNews()
    store = NewsStore(prov, tmp_path, timezone=NY)
    assert prov.cache is None  # a provider saját cache-e kikapcsolva
    a = store.get_news("AAA", "2025-03-01", today=pd.Timestamp("2025-03-10"))
    assert prov.calls == [("2025-03-01", "2025-03-10")]
    b = store.get_news("AAA", "2025-03-02", today=pd.Timestamp("2025-03-12"))
    assert prov.calls[-1] == ("2025-03-09", "2025-03-12")  # csak a vége (+1 nap átfedés)
    assert len(prov.calls) == 2
    assert not b["url"].duplicated().any()
    assert b["published_at"].min() >= pd.Timestamp("2025-03-02", tz=NY)
    assert b["published_at"].max() < pd.Timestamp("2025-03-13", tz=NY)
    assert len(b) == 11 * 31 and len(a) == 10 * 31
    store.get_news("AAA", "2025-02-25", today=pd.Timestamp("2025-03-12"))
    assert ("2025-02-25", "2025-03-01") in prov.calls  # korábbi kezdés: csak az eleje


def test_news_store_seeds_from_old_cache(tmp_path):
    old = FakeNews().get_news("AAA", "2025-01-01", "2025-03-10")
    old["published_at"] = pd.to_datetime(old["published_at"]).dt.tz_convert(NY)
    old.to_pickle(tmp_path / "news_fh_AAA_old.pkl")
    FakeNews().get_news("BBB", "2025-01-01", "2025-03-20").to_pickle(tmp_path / "news_fh_x.pkl")
    prov = FakeNews()
    store = NewsStore(prov, tmp_path, timezone=NY, seed_dir=tmp_path)
    store.get_news("AAA", "2025-02-01", today=pd.Timestamp("2025-03-12"))
    assert prov.calls == [("2025-03-09", "2025-03-12")]


# -- parancssor, végig, hálózat nélkül -------------------------------------------------

def test_cli_end_to_end(tmp_path, monkeypatch):
    cfg = load_config()
    cfg["data"]["cache_dir"] = str(tmp_path / "cache")
    cfg["nlp"]["cache_scores"] = False

    class FakePrices:
        def get_prices(self, t, start, end=None, interval="1d"):
            if t == "BAD":
                raise ValueError("nincs adat")
            return _prices(300)

    monkeypatch.setattr(report_cli, "price_provider_from_config", lambda c: FakePrices())
    monkeypatch.setattr(report_cli, "news_provider_from_config", lambda c: FakeNews())
    monkeypatch.setattr(report_cli, "sentiment_model_from_config", lambda c, m=None: FakeModel())
    now = pd.Timestamp("2025-06-30 03:00", tz=NY)
    rc = report_cli.main(["--tickers", "AAA", "BAD", "--out", str(tmp_path / "out")], cfg, now=now)
    assert rc == 0
    page = (tmp_path / "out" / "jelentes_2025-06-30.html").read_text(encoding="utf-8")
    assert "AAA" in page and "Hiba, kimaradt" in page
    assert (tmp_path / "out" / "jelentes_2025-06-30.txt").exists()


def test_own_tickers_first_and_marked(tmp_path, monkeypatch):
    from tozsde.report import TickerReport, order_reports
    a = TickerReport("AAA", {}, {}, flags=["x"])
    b = TickerReport("BBB", {}, {}, flags=["x", "y"])
    c = TickerReport("OWN", {}, {}, own=True)
    e = TickerReport("ERR", {}, {}, error="hiba")
    assert [r.ticker for r in order_reports([a, e, b, c])] == ["OWN", "BBB", "AAA", "ERR"]

    cfg = load_config()
    cfg["data"]["cache_dir"] = str(tmp_path / "cache")
    cfg["data"]["tickers"] = ["AAA", "OWN"]
    cfg["data"]["own_tickers"] = ["OWN"]
    cfg["data"]["new_tickers"] = ["AAA"]
    cfg["nlp"]["cache_scores"] = False

    class FakePrices:
        def get_prices(self, t, start, end=None, interval="1d"):
            return _prices(300)

    monkeypatch.setattr(report_cli, "price_provider_from_config", lambda c: FakePrices())
    monkeypatch.setattr(report_cli, "news_provider_from_config", lambda c: FakeNews())
    monkeypatch.setattr(report_cli, "sentiment_model_from_config", lambda c, m=None: FakeModel())
    now = pd.Timestamp("2025-06-30 03:00", tz=NY)
    assert report_cli.main(["--out", str(tmp_path / "out")], cfg, now=now) == 0
    txt = (tmp_path / "out" / "jelentes_2025-06-30.txt").read_text(encoding="utf-8")
    assert txt.index("OWN [SAJÁT]") < txt.index("■ AAA")
    page = (tmp_path / "out" / "jelentes_2025-06-30.html").read_text(encoding="utf-8")
    assert "<span class='own'>saját</span>" in page
    assert "■ AAA [FRISS]" in txt and "<span class='new'>friss</span>" in page


def test_capped_flag_wording():
    price = {"vol_level": "szokásos", "trend": "emelkedő", "from_high": -0.05,
             "vol": 0.2, "chg_1d": 0.001}
    sent = {"label": "a szokásos körül", "fresh_label": "kevés friss hír", "reliable": False,
            "capped": True}
    assert "levághatta" in build_flags(price, sent, report_settings({}))[0]


# -- kitörés-gyanú -------------------------------------------------------------

def _squeeze_prices():
    """250 nap erős kilengés, majd 30 nap nagyon szűk sáv a csúcs közelében."""
    df = _prices(280, drift=0.0)
    rng = np.random.default_rng(5)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 280)))
    c[-30:] = c[-31] * (1 + rng.normal(0, 0.001, 30))
    c[-30:] = np.maximum(c[-30:], c[-31] * 0.999)
    c[-50:-30] = np.minimum(c[-50:-30], c[-31])   # előtte nincs magasabb csúcs
    df["close"] = df["adj_close"] = df["open"] = c
    return df


def test_breakout_flags_squeeze_near_high_without_lookahead():
    from tozsde.report.indicators import breakout_frame
    df = _squeeze_prices()
    b = breakout_frame(df)
    assert b["signal"].iloc[-20:].any() and not b["signal"].iloc[:200].any()
    assert breakout_frame(df.iloc[:260])["signal"].equals(b["signal"].iloc[:260])
    sent = {"z": 1.5}
    from tozsde.report.daily import breakout_reason
    why = breakout_reason(df.loc[:b.index[b["signal"]][-1]], sent, report_settings({}))
    assert breakout_reason(df.iloc[:200], sent, report_settings({})) is None
    assert "szűkülő ársáv" in why and "pozitív hírhangulat" in why and "nincs megugró forgalom" in why


def test_breakout_backtest_summary():
    from tozsde.backtest.breakout import forward, summary
    f = forward(_squeeze_prices(), 0.0025, report_settings({})["breakout"])
    assert {"ret5", "up10", "signal"} <= set(f.columns) and f["ret10"].notna().all()
    t = summary({"X": f})
    assert t.loc["minden nap (véletlen)", "db"] == len(f)


def test_candle_patterns_no_lookahead_and_backtest():
    from tozsde.backtest.candles import forward, summary
    from tozsde.report.indicators import candle_patterns
    df = _prices(400)
    df.loc[df.index[-3:], ["open", "close"]] = [[100, 90], [89, 89.5], [90, 97]]  # hajnalcsillag
    df.loc[df.index[-23:-3], "close"] = 110
    f = candle_patterns(df)
    assert candle_patterns(df.iloc[:300]).equals(f.iloc[:300])
    t = summary({"X": forward(df, 0.0025)})
    assert t.loc["minden nap (véletlen)", "db"] == len(df) - 5


def test_price_patterns_no_lookahead():
    from tozsde.backtest.patterns import detect
    p = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.02, 1500)))
    a, b = detect(p), detect(p[:1000])
    assert sum(v.sum() for v in a.values()) > 0
    assert all((a[k][:1000] == b[k]).all() for k in a)
