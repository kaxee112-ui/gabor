import numpy as np
import pandas as pd
import pytest

from tozsde.backtest import SentimentStrategy, backtest_kwargs_from_config, strategy_from_config
from tozsde.config import load_config
from tozsde.nlp import SentimentModel
from tozsde.validation import make_splits, param_grid, walk_forward_backtest

from test_backtest import random_bars


def test_param_grid_keeps_order():
    g = param_grid({"entry_z": [0.5, 1.0], "lookback": [60, 20]})
    assert g[0] == {"entry_z": 0.5, "lookback": 60} and len(g) == 4
    assert param_grid(None) == [{}]


@pytest.mark.parametrize("method", ["walk_forward", "timeseries_split"])
def test_splits_ordered_with_gap(method):
    sp = make_splits(250, method, train_size=120, test_size=40, gap=1, n_splits=3)
    assert len(sp) == 3
    prev_end = -1
    for tr, te in sp:
        assert tr.max() + 1 < te.min()        # gap
        assert te.min() > prev_end            # nincs átfedő teszt
        prev_end = te.max()


def test_too_little_data_is_clear_error():
    with pytest.raises(ValueError, match="Kevés adat"):
        make_splits(100, "walk_forward", train_size=120, test_size=40)


class Spy(SentimentStrategy):
    """Feljegyzi, meddig látta az adatot."""
    seen: list = []

    def generate_signals(self, data):
        Spy.seen.append(data.index[-1])
        return super().generate_signals(data)


def test_train_selection_never_sees_test_data():
    df = random_bars(400)
    data = {"A": df}
    Spy.seen = []
    wf = walk_forward_backtest(data, lambda p: Spy(**p), {"entry_z": [0.5, 1.0]},
                               eval_start=df.index[100], train_size=120, test_size=40, gap=1)
    f = wf.folds
    # a tanuló futások csak a tanuló szakasz végéig látnak
    for _, row in f.iterrows():
        assert row["train_end"] < row["test_start"]
    assert max(Spy.seen) <= f["test_end"].max()
    assert set(Spy.seen) <= set(f["train_end"]) | set(f["test_end"])
    # az OOS hozam csak a teszt szakaszokból áll, átfedés nélkül
    assert wf.oos_returns.index.is_unique
    assert wf.oos_returns.index.min() == f["test_start"].min()
    assert len(wf.oos_returns) == 40 * len(f)


def test_future_change_does_not_affect_earlier_folds():
    df = random_bars(400)
    kw = dict(grid={"entry_z": [0.5, 1.0], "lookback": [60, 20]}, eval_start=df.index[100],
              train_size=120, test_size=40, gap=1)
    base = walk_forward_backtest({"A": df}, lambda p: SentimentStrategy(**p), **kw)
    df2 = df.copy()
    cut = base.folds["test_end"].iloc[0]
    df2.loc[df2.index > cut, ["open", "high", "low", "close"]] *= 2
    df2.loc[df2.index > cut, "sentiment_ewm"] = -3
    alt = walk_forward_backtest({"A": df2}, lambda p: SentimentStrategy(**p), **kw)
    a, b = base.folds.iloc[0], alt.folds.iloc[0]
    assert a["params"] == b["params"] and a["test_return"] == b["test_return"]


def test_with_config_runs():
    cfg = load_config()
    v = cfg["validation"]
    df = random_bars(400)
    wf = walk_forward_backtest({"A": df}, lambda p: strategy_from_config(cfg, **p),
                               v["param_grid"], df.index[120], train_size=v["train_size"],
                               test_size=v["test_size"], gap=v["gap"],
                               **backtest_kwargs_from_config(cfg))
    for k in ("sharpe", "sortino", "max_drawdown", "profit_factor", "mean_train_sharpe"):
        assert k in wf.metrics


def test_cli_runs_offline(monkeypatch, tmp_path, capsys):
    import tozsde.backtest.pipeline as pl
    import tozsde.validation.__main__ as cli

    rng = np.random.default_rng(3)
    df = random_bars(450)
    prices = df[["open", "high", "low", "close"]].assign(adj_close=df["close"], volume=1e6)
    news_t = df.index[150:].repeat(30) - pd.Timedelta("3h")
    news = pd.DataFrame({"published_at": news_t, "ticker": "X",
                         "headline": rng.choice(["beat", "miss", "flat"], len(news_t)),
                         "summary": "", "source": "t", "url": ""})

    class P:
        def get_prices(self, *a, **k):
            return prices

        def get_news(self, *a, **k):
            return news

    class FakeModel(SentimentModel):
        name = "fake"

        def score(self, texts):
            return np.array([1.0 if "beat" in t else -1.0 if "miss" in t else 0.0 for t in texts])

    monkeypatch.setattr(pl, "price_provider_from_config", lambda cfg: P())
    monkeypatch.setattr(pl, "news_provider_from_config", lambda cfg: P())
    monkeypatch.setattr(cli, "sentiment_model_from_config", lambda cfg, m=None: FakeModel())
    cfg = load_config()
    cfg["data"]["cache_dir"] = str(tmp_path)
    assert cli.main(["--tickers", "X", "--news-start", "2025-08-01"], cfg) == 0
    out = capsys.readouterr().out
    assert "Összefűzött out-of-sample" in out and "Sharpe" in out
    assert (tmp_path / "walkforward_folds_fake.csv").exists()
    assert "NaN" not in out
