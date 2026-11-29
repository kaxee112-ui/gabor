import numpy as np
import pandas as pd
import pytest
from test_backtest import FULL, NO_COST, PLAIN, Fixed, W, bars, random_bars

from tozsde.backtest import SentimentBrake, brake_from_config, run_backtest
from tozsde.config import load_config
from tozsde.nlp import SentimentModel
from tozsde.portfolio import PortfolioRules


def _df(sent, news=50.0):
    df = bars([100.0] * len(sent))
    df["sentiment_ewm"] = sent
    df["news_count"] = news
    df["news_baseline"] = 50.0
    df["sentiment_reliable"] = True
    return df


def test_brake_triggers_on_strong_negative_and_releases():
    sent = [0.1, -0.1, 0.1, -0.1, 0.1, -3.0, -2.0, -0.5, 0.5, 0.5]
    s = SentimentBrake(lookback=5, min_periods=3, brake_z=1.0, release_z=0.0, scale=0.0)
    sig = s.generate_signals(_df(sent)).tolist()
    assert sig[:5] == [1.0] * 5          # nincs fék, mindig long
    assert sig[5] == 0.0                 # erős negatív -> zár
    assert sig[-1] == 1.0                # visszatért -> újra long


def test_brake_holds_state_on_unreliable_day():
    sent = [0.1, -0.1, 0.1, -0.1, 0.1, -3.0, 2.0, 2.0]
    news = [50, 50, 50, 50, 50, 50, 5, 50]  # a 6. napon kevés hír: nem enged fel
    s = SentimentBrake(lookback=5, min_periods=3, brake_z=1.0, scale=0.5, min_news_count=20)
    sig = s.generate_signals(_df(sent, news)).tolist()
    assert sig[5] == 0.5 and sig[6] == 0.5 and sig[7] == 1.0


def test_brake_no_brake_before_coverage():
    sent = [np.nan] * 3 + [0.1, -0.1, 0.1]
    s = SentimentBrake(lookback=5, min_periods=3)
    assert s.generate_signals(_df(sent)).tolist() == [1.0] * 6


def test_brake_scale_validated():
    with pytest.raises(ValueError):
        SentimentBrake(scale=1.5)


def test_partial_signal_halves_position_immediately():
    # napi rebalance nélkül (heti) is azonnal igazít, ha a jelszint változik
    df = bars([100.0] * 12, warmup=W)
    weekly = PortfolioRules(weighting="equal", target_vol=None, rebalance="weekly")
    r = run_backtest(df, Fixed([1, 1, 1, 0.5, 0.5, 0.5, 1, 1, 1, 1, 1, 1]), NO_COST, FULL, None, weekly)
    w = r.positions.iloc[:, 0].round(6).tolist()
    assert w[W + 1] == 1.0 and w[W + 4] == 0.5 and w[W + 7] == 1.0
    assert r.metrics["n_trades"] == 1    # méretváltás nem új kötés


def test_brake_reduces_exposure_and_charges_costs():
    df = random_bars(300)
    kw = dict(costs=NO_COST, limits=FULL, stop_rule=None, portfolio=PLAIN)
    long_m = run_backtest(df, Fixed(1.0), **kw).metrics
    br = run_backtest(df, SentimentBrake(brake_z=1.0, scale=0.0), **kw)
    assert br.metrics["exposure"] < long_m["exposure"]
    assert (br.signals.iloc[:, 0] < 1).any()


def test_brake_from_config_uses_strategy_reliability():
    cfg = load_config()
    b = brake_from_config(cfg, "VADER", brake_z=2.0)
    assert b.brake_z == 2.0 and b.name == "Vészfék (VADER)"
    assert b.min_news_count == cfg["strategy"]["min_news_count"]


def test_brake_cli_runs_offline(monkeypatch, tmp_path, capsys):
    import tozsde.backtest.brake as cli
    import tozsde.backtest.pipeline as pl

    rng = np.random.default_rng(5)
    df = random_bars(500)
    prices = df[["open", "high", "low", "close"]].assign(adj_close=df["close"], volume=1e6)
    news_t = df.index[150:].repeat(30) - pd.Timedelta("3h")
    news = pd.DataFrame({"published_at": news_t, "ticker": "X",
                         "headline": rng.choice(["great beat upgrade", "bad miss downgrade",
                                                 "stock moves"], len(news_t), p=[0.3, 0.3, 0.4]),
                         "summary": "", "source": "t", "url": ""})

    class P:
        def get_prices(self, *a, **k):
            return prices

        def get_news(self, *a, **k):
            return news

    monkeypatch.setattr(pl, "price_provider_from_config", lambda cfg: P())
    monkeypatch.setattr(pl, "news_provider_from_config", lambda cfg: P())

    class FakeModel(SentimentModel):
        name = "fake"

        def score(self, texts):
            return np.array([1.0 if "beat" in t else -1.0 if "miss" in t else 0.0 for t in texts])

    monkeypatch.setattr(cli, "sentiment_model_from_config", lambda cfg, m=None: FakeModel())
    cfg = load_config()
    cfg["data"]["cache_dir"] = str(tmp_path)
    cfg["nlp"]["cache_scores"] = False
    assert cli.main(["--tickers", "X", "--models", "vader", "--news-start", "2025-08-01"], cfg) == 0
    out = capsys.readouterr().out
    assert "Vészfék (VADER)" in out and "Mindig long" in out and "Azonos kitettségű long" in out
    assert "Walk-forward" in out
    assert (tmp_path / "brake_equity.csv").exists() and (tmp_path / "brake_per_ticker.csv").exists()
