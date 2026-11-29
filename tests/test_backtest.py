import numpy as np
import pandas as pd
import pytest

from tozsde.backtest import (AlwaysLong, CostModel, SentimentStrategy, Strategy,
                             backtest_kwargs_from_config, run_backtest, strategy_from_config)
from tozsde.config import load_config
from tozsde.nlp import SentimentModel
from tozsde.portfolio import PortfolioRules, rebalance_days, target_weights
from tozsde.risk import RiskLimits, StopRule

TZ = "America/New_York"
NO_COST = CostModel(0, 0, 0)
PLAIN = PortfolioRules(weighting="equal", target_vol=None, rebalance="daily")
FULL = RiskLimits(max_position_weight=1.0, max_gross_exposure=1.0, max_drawdown_stop=None)


W = 2  # bemelegítő barok: az egyenlő súlyhoz kell egy előző napi hozam


def bars(close, open_=None, high=None, low=None, start="2025-01-02", warmup=0):
    close = np.asarray(close, float)
    if warmup:
        close = np.r_[[close[0]] * warmup, close]
        open_ = None if open_ is None else np.r_[[np.asarray(open_)[0]] * warmup, open_]
    idx = pd.bdate_range(start, periods=len(close)).tz_localize(None) + pd.Timedelta("16h")
    df = pd.DataFrame({"open": close if open_ is None else open_, "close": close},
                      index=idx.tz_localize(TZ))
    df["high"] = df[["open", "close"]].max(axis=1) if high is None else high
    df["low"] = df[["open", "close"]].min(axis=1) if low is None else low
    return df


def random_bars(n=300, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, n)))
    o = c * np.exp(rng.normal(0, 0.005, n))
    df = bars(c, o)
    df["high"] = np.maximum(df[["open", "close"]].max(axis=1), c * 1.01)
    df["low"] = np.minimum(df[["open", "close"]].min(axis=1), c * 0.99)
    df["sentiment_ewm"] = pd.Series(rng.normal(0, 1, n), index=df.index).ewm(halflife=3).mean()
    df["news_count"] = 50.0
    df["news_baseline"] = 50.0
    df["sentiment_reliable"] = True
    return df


class Fixed(Strategy):
    """Rögzített jel; listánál a bemelegítő barokra 0 kerül elé."""
    def __init__(self, values, warmup=W):
        self.values = values if np.isscalar(values) else [0.0] * warmup + list(values)

    def generate_signals(self, data):
        return pd.Series(self.values, index=data.index, dtype=float)


def test_signal_executes_next_open_not_same_bar():
    # a jel a 2. bar (index 1) zárásakor születik; a 2. napi nagy emelkedésből nem részesedhet
    df = bars([100, 110, 121, 121], open_=[100, 100, 121, 121], warmup=W)
    r = run_backtest(df, Fixed([0, 1, 1, 1]), NO_COST, FULL, None, PLAIN)
    assert r.returns.iloc[W + 1] == 0        # a jel napján még nincs pozíció
    assert r.returns.iloc[W + 2] == 0        # belépés a 121-es nyitón, zárás 121
    assert r.trades.iloc[0]["entry_price"] == 121
    assert r.trades.iloc[0]["entry_time"] == df.index[W + 2]


def test_future_data_does_not_change_past_results():
    df = random_bars()
    s = SentimentStrategy()
    kw = dict(stop_rule=StopRule(0.05))
    base = run_backtest(df, s, **kw)
    cut = 200
    df2 = df.copy()
    df2.iloc[cut:, :4] *= 3.0                # jövőbeli árak és hangulat megváltoztatása
    df2.iloc[cut:, df.columns.get_loc("sentiment_ewm")] = -5
    alt = run_backtest(df2, s, **kw)
    pd.testing.assert_series_equal(base.equity.iloc[:cut], alt.equity.iloc[:cut])
    pd.testing.assert_frame_equal(base.positions.iloc[:cut], alt.positions.iloc[:cut])


def test_round_trip_costs_are_charged():
    df = bars([100] * 5, warmup=W)
    c = CostModel(commission_bps=5, spread_bps=10, slippage_bps=5)   # 15 bp / oldal
    r = run_backtest(df, Fixed([1, 1, 0, 0, 0]), c, FULL, None, PLAIN)
    assert r.equity.iloc[-1] == pytest.approx(10_000 - 2 * 15)   # 2 x 15 bp a 10 000-en
    assert r.metrics["total_return"] < 0                  # lapos áron a költség a veszteség
    assert r.metrics["gross_total_return"] == pytest.approx(0, abs=1e-9)


def test_no_signal_no_trades_no_costs():
    r = run_backtest(random_bars(), Fixed(0.0))
    assert r.metrics["n_trades"] == 0 and r.costs.sum() == 0
    assert r.equity.iloc[-1] == 10_000


def test_stop_gap_fills_at_open_and_blocks_reentry():
    # belépés 100-on, a 3. nap 90-en nyit (gap a 95-ös stop alá)
    df = bars([100, 100, 100, 90, 95, 96], open_=[100, 100, 100, 90, 95, 96], warmup=W)
    r = run_backtest(df, Fixed(1.0), NO_COST, FULL, StopRule(0.05, reentry_bars=None), PLAIN)
    t = r.trades
    assert t.iloc[0]["exit_reason"] == "stop" and t.iloc[0]["exit_price"] == 90
    assert len(t) == 1                      # a jel még long, de stop után nem lép vissza
    assert r.positions.iloc[-1].abs().sum() == 0


def test_stop_reentry_after_cooldown():
    df = bars([100, 100, 100, 90] + [90] * 6, open_=[100, 100, 100, 90] + [90] * 6, warmup=W)
    r = run_backtest(df, Fixed(1.0), NO_COST, FULL, StopRule(0.05, reentry_bars=3), PLAIN)
    t = r.trades
    assert t.iloc[0]["exit_reason"] == "stop"
    assert t.iloc[1]["entry_time"] == df.index[W + 3 + 4]   # 3 bar szünet, utána a nyitón


def test_drawdown_breaker_flattens_and_pauses():
    c = [100, 100, 100, 70, 70, 70, 70, 70, 70, 70]
    df = bars(c, open_=c, warmup=W)
    lim = RiskLimits(1.0, 1.0, max_drawdown_stop=0.2, cooldown_bars=3)
    r = run_backtest(df, Fixed(1.0), NO_COST, lim, None, PLAIN)
    assert r.drawdown_events == [df.index[W + 3]]
    pos = r.positions.iloc[:, 0]
    assert (pos.iloc[W + 4:W + 7] == 0).all()  # 3 nap szünet a kioldás után
    assert pos.iloc[W + 7] > 0                 # utána újra belép
    assert r.trades.iloc[0]["exit_reason"] == "drawdown"


def test_risk_limits_cap_weights():
    df = random_bars()
    data = {"A": df, "B": random_bars(seed=1)}
    lim = RiskLimits(max_position_weight=0.25, max_gross_exposure=0.4, max_drawdown_stop=None)
    r = run_backtest(data, AlwaysLong(), NO_COST, lim, None,
                     PortfolioRules(weighting="equal", target_vol=None, rebalance="daily"))
    # zárási súly az árfolyammozgás miatt kicsit eltérhet a céltól
    assert r.positions.abs().sum(axis=1).max() < 0.42
    assert r.positions.max().max() < 0.25 * 1.06


def test_target_weights_ignore_todays_return_for_vol():
    df = random_bars()
    closes = pd.DataFrame({"A": df["close"], "B": random_bars(seed=2)["close"]})
    sig = pd.DataFrame(1.0, index=closes.index, columns=closes.columns)
    w = target_weights(sig, closes)
    c2 = closes.copy()
    c2.iloc[-1] *= 2
    pd.testing.assert_frame_equal(w, target_weights(sig, c2))


def test_weekly_rebalance_days():
    idx = pd.bdate_range("2025-01-06", periods=10).tz_localize(TZ)   # hétfő
    rb = rebalance_days(idx, "weekly")
    assert rb.tolist() == [True, False, False, False, False, True, False, False, False, False]


def test_trade_start_limits_evaluation_period():
    df = random_bars()
    r = run_backtest(df, AlwaysLong(), trade_start=df.index[150])
    assert r.returns.index[0] == df.index[150]
    assert r.trades["entry_time"].min() > df.index[150]


def test_sentiment_strategy_holds_state_on_unreliable_day():
    df = bars([100] * 6)
    df["sentiment_ewm"] = [0.0, 0.0, 1.0, 1.0, -1.0, -1.0]
    df["news_count"] = [50, 50, 50, 50, 5, 50]
    df["sentiment_reliable"] = True
    s = SentimentStrategy(lookback=3, min_periods=2, entry_z=0.5, min_news_count=20)
    sig = s.generate_signals(df).tolist()
    assert sig[2] == 1          # szokatlanul pozitív -> long
    assert sig[4] == 1          # 5 hír: nem cselekszik, tartja a longot
    assert sig[5] == 0          # megbízható negatív -> kilép


def test_sentiment_no_position_before_news_coverage():
    df = random_bars()
    df.iloc[:100, df.columns.get_loc("sentiment_ewm")] = np.nan
    sig = SentimentStrategy().generate_signals(df)
    assert (sig.iloc[:100] == 0).all()


def test_config_builds_engine_parts():
    cfg = load_config()
    kw = backtest_kwargs_from_config(cfg)
    assert kw["costs"].per_side_rate > 0
    s = strategy_from_config(cfg)
    assert s.min_news_count > 0
    r = run_backtest(random_bars(), s, **kw)
    assert {"sharpe", "sortino", "max_drawdown", "profit_factor"} <= set(r.metrics)


def test_cli_runs_offline(monkeypatch, tmp_path, capsys):
    import tozsde.backtest.__main__ as cli

    rng = np.random.default_rng(3)
    df = random_bars(400)
    prices = df[["open", "high", "low", "close"]].assign(adj_close=df["close"], volume=1e6)
    news_t = df.index[150:].repeat(30) - pd.Timedelta("3h")
    news = pd.DataFrame({"published_at": news_t, "ticker": "X",
                         "headline": rng.choice(["great beat upgrade", "bad miss downgrade",
                                                 "stock moves"], len(news_t)),
                         "summary": "", "source": "t", "url": ""})

    class P:
        def get_prices(self, *a, **k):
            return prices

        def get_news(self, *a, **k):
            return news

    import tozsde.backtest.pipeline as pl
    monkeypatch.setattr(pl, "price_provider_from_config", lambda cfg: P())
    monkeypatch.setattr(pl, "news_provider_from_config", lambda cfg: P())

    class FakeModel(SentimentModel):  # VADER-szótár letöltése nélkül
        name = "fake"

        def score(self, texts):
            return np.array([1.0 if "beat" in t else -1.0 if "miss" in t else 0.0 for t in texts])

    monkeypatch.setattr(cli, "sentiment_model_from_config", lambda cfg, m=None: FakeModel())
    cfg = load_config()
    cfg["data"]["cache_dir"] = str(tmp_path)
    cfg["nlp"]["cache_scores"] = False
    assert cli.main(["--tickers", "X", "--news-start", "2025-08-01"], cfg) == 0
    out = capsys.readouterr().out
    assert "Sharpe" in out and "Mindig long" in out
    assert (tmp_path / "backtest_trades_fake.csv").exists()

    # két tickerrel tickerenkénti bontás is készül
    news2 = news.assign(ticker="Y")
    monkeypatch.setattr(P, "get_news", lambda self, t, *a, **k: news if t == "X" else news2)
    assert cli.main(["--tickers", "X", "Y", "--news-start", "2025-08-01"], cfg) == 0
    out = capsys.readouterr().out
    assert "Tickerenként" in out and "/ 2 tickeren" in out
    pt = pd.read_csv(tmp_path / "backtest_per_ticker_fake.csv", index_col=0)
    assert list(pt.index) == ["X", "Y"]


def test_win_rate_counts_open_winning_trade():
    # egy stoppal zárt vesztes, utána egy nyitva maradt nyerő kötés
    c = [100, 100, 100, 90] + [90] * 4 + [100, 110]
    df = bars(c, open_=c, warmup=W)
    r = run_backtest(df, Fixed(1.0), NO_COST, FULL, StopRule(0.05, reentry_bars=3), PLAIN)
    assert r.metrics["n_trades"] == 2 and r.metrics["open_trades"] == 1
    assert r.metrics["win_rate"] == 0.5
