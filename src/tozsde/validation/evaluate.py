"""Walk-forward értékelés: paraméterválasztás csak a múltból, mérés a még nem látott szakaszon.

Folyamat szakaszonként (fold):
    1. TANULÓ szakasz: a kis paraméterrácsból (pl. 3 x 2 kombináció) mindegyiket
       lefuttatjuk a backtest motorral, KIZÁRÓLAG a tanuló szakasz végéig levágott
       adaton. A legjobb (alapból Sharpe szerint, költségek után) nyer; holtversenynél
       a rácsban előbb álló (a config alapértéke áll elöl).
    2. `gap` nap kihagyás (szivárgás ellen).
    3. TESZT szakasz: a kiválasztott paraméterrel, a teszt szakasz végéig levágott
       adaton fut, de csak a teszt szakasztól kereskedik. A korábbi adat csak
       bemelegítés (gördülő ablakok), jövőbeli adat soha nem látszik.
A végső eredmény az összefűzött teszt (out-of-sample) szakaszoké, nem a legjobb
tanuló futás. A tanuló és a teszt Sharpe közti nagy különbség overfittingre utal.
"""
from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..backtest import AlwaysLong, Strategy, run_backtest
from ..metrics import summary
from .walk_forward import walk_forward_splits

METHODS = ("walk_forward", "timeseries_split")
SCORES = ("sharpe", "sortino", "profit_factor", "total_return")


def param_grid(grid: dict[str, Iterable[Any]] | None) -> list[dict[str, Any]]:
    """{"entry_z": [0.5, 1.0], "lookback": [60]} -> [{...}, {...}], a megadott sorrendben."""
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(list(grid[k]) for k in keys))]


def make_splits(n: int, method: str = "walk_forward", train_size: int = 120,
                test_size: int = 40, gap: int = 1, expanding: bool = True,
                n_splits: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train_idx, test_idx) párok időrendben, átfedő teszt szakasz nélkül."""
    if method == "walk_forward":
        splits = list(walk_forward_splits(n, train_size, test_size, gap, expanding))
    elif method == "timeseries_split":
        from sklearn.model_selection import TimeSeriesSplit
        tss = TimeSeriesSplit(n_splits=n_splits, gap=gap, test_size=test_size or None)
        splits = list(tss.split(np.arange(n)))
    else:
        raise ValueError(f"Ismeretlen validációs módszer: {method!r} ({', '.join(METHODS)})")
    if not splits:
        raise ValueError(f"Kevés adat a felosztáshoz: {n} nap, train {train_size} + gap {gap} + "
                         f"test {test_size} kellene legalább. Csökkentsd a validation méreteit.")
    return splits


def _score(metrics: dict, score: str) -> float:
    v = metrics.get(score, float("nan"))
    return float("-inf") if v is None or np.isnan(v) else float(v)


def _cut(data: dict[str, pd.DataFrame], end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    return {t: df.loc[:end] for t, df in data.items()}


@dataclass
class WalkForwardResult:
    folds: pd.DataFrame                       # szakaszonkénti összesítő
    oos_returns: pd.Series                    # összefűzött teszt-hozam (stratégia)
    oos_benchmark: pd.Series                  # összefűzött teszt-hozam (viszonyítás)
    metrics: dict = field(default_factory=dict)
    benchmark_metrics: dict = field(default_factory=dict)
    trades: pd.DataFrame | None = None        # a teszt szakaszok kötései


def walk_forward_backtest(data: dict[str, pd.DataFrame],
                          make_strategy: Callable[[dict[str, Any]], Strategy],
                          grid: dict[str, Iterable[Any]] | None = None,
                          eval_start: pd.Timestamp | str | None = None,
                          method: str = "walk_forward", train_size: int = 120,
                          test_size: int = 40, gap: int = 1, expanding: bool = True,
                          n_splits: int = 3, score: str = "sharpe",
                          benchmark: Strategy | None = None,
                          **backtest_kwargs) -> WalkForwardResult:
    """Walk-forward értékelés (lásd a modul leírását).

    make_strategy: paraméter-dict -> Strategy (a rács egy pontjából stratégia).
    eval_start: ettől a naptól osztjuk fel az időt (pl. a hírlefedettség kezdete);
        a korábbi adat csak bemelegítés.
    backtest_kwargs: a run_backtest további argumentumai (költség, limitek, stop...).
    """
    if score not in SCORES:
        raise ValueError(f"Ismeretlen pontozás: {score!r} ({', '.join(SCORES)})")
    benchmark = benchmark or AlwaysLong()
    backtest_kwargs.pop("trade_start", None)
    index = None
    for df in data.values():
        index = df.index if index is None else index.intersection(df.index)
    if eval_start is not None:
        es = pd.Timestamp(eval_start)
        es = es.tz_localize(index.tz) if es.tzinfo is None else es
        index = index[index >= es]
    splits = make_splits(len(index), method, train_size, test_size, gap, expanding, n_splits)
    combos = param_grid(grid)
    ppy = backtest_kwargs.get("periods_per_year", 252)
    rf = backtest_kwargs.get("risk_free_rate", 0.0)

    rows, oos, oos_b, trades = [], [], [], []
    for k, (tr, te) in enumerate(splits, 1):
        tr_start, tr_end = index[tr[0]], index[tr[-1]]
        te_start, te_end = index[te[0]], index[te[-1]]
        train_data = _cut(data, tr_end)
        best, best_score, best_m = None, float("-inf"), {}
        for params in combos:
            m = run_backtest(train_data, make_strategy(params), trade_start=tr_start,
                             **backtest_kwargs).metrics
            sc = _score(m, score)
            if best is None or sc > best_score:
                best, best_score, best_m = params, sc, m
        test_data = _cut(data, te_end)
        res = run_backtest(test_data, make_strategy(best), trade_start=te_start, **backtest_kwargs)
        bres = run_backtest(test_data, benchmark, trade_start=te_start, **backtest_kwargs)
        oos.append(res.returns)
        oos_b.append(bres.returns)
        if res.trades is not None and len(res.trades):
            trades.append(res.trades.assign(fold=k))
        rows.append({
            "fold": k, "train_start": tr_start, "train_end": tr_end,
            "test_start": te_start, "test_end": te_end,
            "params": ", ".join(f"{p}={v}" for p, v in best.items()) or "-",
            "train_sharpe": best_m.get("sharpe", float("nan")),
            "test_sharpe": res.metrics["sharpe"],
            "test_return": res.metrics["total_return"],
            "benchmark_return": bres.metrics["total_return"],
            "test_max_drawdown": res.metrics["max_drawdown"],
            "test_trades": res.metrics["n_trades"],
        })

    oos_r = pd.concat(oos).sort_index()
    oos_br = pd.concat(oos_b).sort_index()
    m = summary(oos_r, rf, ppy)
    bm = summary(oos_br, rf, ppy)
    folds = pd.DataFrame(rows)
    m["mean_train_sharpe"] = float(folds["train_sharpe"].replace([np.inf, -np.inf], np.nan).mean())
    m["mean_test_sharpe"] = float(folds["test_sharpe"].mean())
    m["folds_beating_benchmark"] = int((folds["test_return"] > folds["benchmark_return"]).sum())
    m["n_folds"] = len(folds)
    m["param_changes"] = int((folds["params"] != folds["params"].shift(1)).sum() - 1)
    tr_df = pd.concat(trades, ignore_index=True) if trades else None
    return WalkForwardResult(folds=folds, oos_returns=oos_r, oos_benchmark=oos_br,
                             metrics=m, benchmark_metrics=bm, trades=tr_df)
