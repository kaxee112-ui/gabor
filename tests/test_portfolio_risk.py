import numpy as np
import pandas as pd

from tozsde.portfolio import apply_weight_caps, inverse_volatility_weights, volatility_target_scale
from tozsde.risk import StopRule, check_stop_exit, drawdown_breaker


def test_inverse_vol_weights_no_lookahead():
    rng = np.random.default_rng(1)
    r = pd.DataFrame(rng.normal(0, [0.01, 0.02], (100, 2)), columns=["A", "B"])
    w = inverse_volatility_weights(r, lookback=20)
    r2 = r.copy(); r2.iloc[-1] = 10.0          # extrém utolsó nap
    w2 = inverse_volatility_weights(r2, lookback=20)
    pd.testing.assert_frame_equal(w, w2)       # a mai súly nem látja a mai hozamot
    assert w.iloc[-1, 0] > w.iloc[-1, 1]       # kisebb vol -> nagyobb súly
    assert np.isclose(w.iloc[-1].sum(), 1.0)


def test_weight_caps():
    w = pd.DataFrame({"A": [0.7], "B": [0.3]})
    assert apply_weight_caps(w, 0.5).iloc[0].tolist() == [0.5, 0.3]


def test_vol_target_capped():
    r = pd.Series(np.full(50, 0.0001) * np.tile([1, -1], 25))
    assert volatility_target_scale(r, lookback=10).max() <= 1.0


def test_stop_gap_fills_at_open():
    assert check_stop_exit(1, 100, 90, 92, 88, StopRule(0.05)) == ("stop", 90)


def test_stop_wins_when_both_hit():
    rule = StopRule(stop_loss_pct=0.05, take_profit_pct=0.05)
    assert check_stop_exit(1, 100, 100, 106, 94, rule) == ("stop", 95)


def test_short_stop():
    assert check_stop_exit(-1, 100, 101, 106, 99, StopRule(0.05)) == ("stop", 105)


def test_drawdown_breaker_pauses_after_breach():
    r = pd.Series([0.0, -0.25, 0.1, 0.1, 0.1])
    sw = drawdown_breaker(r, max_dd=0.2, cooldown=2)
    assert sw.tolist() == [1, 1, 0, 0, 1]
