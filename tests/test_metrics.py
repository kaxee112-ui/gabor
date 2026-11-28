import numpy as np
import pandas as pd

from tozsde.metrics import max_drawdown, profit_factor, sharpe_ratio, sortino_ratio


def test_max_drawdown_known_value():
    r = pd.Series([0.10, -0.50, 0.20])  # 1.1 -> 0.55 -> 0.66
    assert np.isclose(max_drawdown(r), -0.5)


def test_profit_factor():
    r = pd.Series([0.02, -0.01, 0.03, -0.02])
    assert np.isclose(profit_factor(r), 0.05 / 0.03)


def test_sharpe_and_sortino_sign():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.01, 1000))
    assert sharpe_ratio(r) > 0 and sortino_ratio(r) > 0
