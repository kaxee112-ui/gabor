"""Visszatesztelő motor: szignál -> pozíció -> nettó hozam költségekkel."""
from .costs import CostModel
from .engine import Strategy, BacktestResult, run_backtest

__all__ = ["CostModel", "Strategy", "BacktestResult", "run_backtest"]
