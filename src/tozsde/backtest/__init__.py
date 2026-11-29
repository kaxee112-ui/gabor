"""Visszatesztelő motor: szignál -> célsúly -> t+1 nyitó végrehajtás költségekkel."""
from .costs import CostModel
from .engine import BacktestResult, Strategy, backtest_metrics, run_backtest
from .factory import (backtest_kwargs_from_config, brake_from_config, costs_from_config, limits_from_config,
                      portfolio_from_config, stop_rule_from_config, strategy_from_config)
from .strategies import AlwaysLong, SentimentBrake, SentimentStrategy

__all__ = ["CostModel", "Strategy", "BacktestResult", "run_backtest", "backtest_metrics",
           "SentimentStrategy", "SentimentBrake", "AlwaysLong",
           "costs_from_config", "limits_from_config", "stop_rule_from_config",
           "portfolio_from_config", "strategy_from_config", "backtest_kwargs_from_config",
           "brake_from_config"]
