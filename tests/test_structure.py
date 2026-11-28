import pandas as pd

from tozsde.backtest import CostModel
from tozsde.config import load_config
from tozsde.validation import walk_forward_splits


def test_config_loads_with_nonzero_costs():
    cfg = load_config()
    bt = cfg["backtest"]
    assert bt["commission_bps"] > 0 and bt["slippage_bps"] > 0


def test_cost_model_charges_turnover():
    pos = pd.Series([0, 1, 1, -1, 0])
    c = CostModel(commission_bps=5, spread_bps=10, slippage_bps=5).cost(pos)
    # turnover: 0,1,0,2,1 ; rate = 15 bp
    assert list((c * 1e4).round(6)) == [0, 15, 0, 30, 15]


def test_walk_forward_no_overlap_and_ordered():
    for train, test in walk_forward_splits(100, train_size=40, test_size=20, gap=2):
        assert train.max() + 2 < test.min()
