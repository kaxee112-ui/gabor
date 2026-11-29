"""A hír-hangulat mint VÉSZFÉK: mérsékli-e a visszaeséseket a "mindig long"-hoz képest?

    python -m tozsde.backtest.brake                     # VADER és FinBERT, a config tickerei
    python -m tozsde.backtest.brake --models vader      # csak VADER
    python -m tozsde.backtest.brake --tickers AAPL MSFT

Az alap a "mindig long" (ugyanazokkal a súly-, stop- és DD-vészfék szabályokkal).
A hangulat vételt nem ad, csak erősen negatív hírnél (z < -brake_z) csökkent vagy
lezár, és ha a hangulat visszatér a szokásosra (z > release_z), visszaáll.

Három összehasonlítás modellenként:
  1. Teljes időszak, a config alapparamétereivel.
  2. "Azonos kitettségű long": mindig long, de állandóan akkora átlagos mérettel,
     amekkorával a fékes változat ténylegesen piacon volt. Ha a fék csak ennyit ér,
     akkor a kisebb visszaesés csupán a kisebb pozíciótól van, nem a hírektől.
  3. Walk-forward: a fék küszöbét / mértékét (brake.param_grid) minden szakaszban
     csak a tanuló adaton választja (brake.score, alapból Sortino), és a következő,
     még nem látott szakaszon méri.
Költség, spread, slippage mindig; a t napi jel a t+1 nyitón teljesül.
Kimenet: data_cache/brake_*.csv. Döntéstámogatás, a múlt nem garancia a jövőre.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from ..config import PROJECT_ROOT, load_config
from ..nlp import sentiment_model_from_config
from ..nlp.pipeline import MODELS
from .__main__ import _fmt
from .engine import Strategy, run_backtest
from .factory import backtest_kwargs_from_config, brake_from_config
from .pipeline import load_sentiment_data
from .strategies import AlwaysLong

LABELS = {"vader": "VADER", "finbert": "FinBERT"}

ROWS = [
    ("total_return", "Teljes hozam (nettó)", "pct"),
    ("sharpe", "Sharpe", "num"),
    ("sortino", "Sortino", "num"),
    ("max_drawdown", "Max Drawdown", "pct"),
    ("profit_factor", "Profit Factor", "num"),
    ("exposure", "Átlagos kitettség", "pct"),
    ("brake_days", "Fékes napok aránya", "pct"),
    ("n_trades", "Kötések száma", "int"),
    ("cost_drag_annual", "Költség / év", "pct"),
]
WF_ROWS = ROWS[:5]


class ScaledLong(Strategy):
    """Mindig long, állandó `level`-szeres mérettel (placebo a vészfékhez)."""

    def __init__(self, level: float, label: str = ""):
        self.level = float(min(max(level, 0.0), 1.0))
        self.label = label

    @property
    def name(self) -> str:
        return f"Azonos kitettségű long ({self.label})" if self.label else "Azonos kitettségű long"

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        return pd.Series(self.level, index=data.index)


def brake_share(res) -> float:
    """A ticker-napok mekkora részén volt behúzva a fék (jel < 1)."""
    s = res.signals
    return float((s < 1.0).to_numpy().mean()) if s is not None and len(s) else float("nan")


def _table(results: dict[str, dict], rows) -> pd.DataFrame:
    return pd.DataFrame({n: [_fmt(m.get(k), kind) for k, _, kind in rows] for n, m in results.items()},
                        index=[label for _, label, _ in rows])


def main(argv: list[str] | None = None, cfg: dict | None = None) -> int:
    from ..validation.evaluate import walk_forward_backtest  # körkörös import ellen itt

    cfg = cfg or load_config()
    d, v, b = cfg["data"], cfg.get("validation", {}), cfg.get("brake", {})
    p = argparse.ArgumentParser(description="Hangulat mint vészfék vs. mindig long (költségekkel).")
    p.add_argument("--tickers", nargs="+", default=d["tickers"])
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--news-start", default=None)
    p.add_argument("--no-walk-forward", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    kw = backtest_kwargs_from_config(cfg)
    grid = b.get("param_grid") or {}
    score = b.get("score", "sortino")
    out_dir = Path(d.get("cache_dir", "data_cache"))
    out_dir = out_dir if out_dir.is_absolute() else PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    full: dict[str, dict] = {}
    wf_sum: dict[str, dict] = {}
    equity: dict[str, pd.Series] = {}
    per_ticker: list[pd.DataFrame] = []
    span = ""
    for mk in args.models:
        label = LABELS.get(mk, mk)
        model = sentiment_model_from_config(cfg, mk)
        data, start = load_sentiment_data(cfg, args.tickers, model, args.news_start,
                                          prefix=f"[vészfék {label}]")
        if not data or start is None:
            print(f"[vészfék] {label}: nincs használható adat, kihagyva.")
            continue
        brake = brake_from_config(cfg, label)
        long_res = run_backtest(data, AlwaysLong(), trade_start=start, **kw)
        br_res = run_backtest(data, brake, trade_start=start, **kw)
        level = br_res.metrics["exposure"] / long_res.metrics["exposure"] \
            if long_res.metrics["exposure"] > 0 else 1.0
        pl_res = run_backtest(data, ScaledLong(level, label), trade_start=start, **kw)
        if AlwaysLong().name not in full:
            full[AlwaysLong().name] = {**long_res.metrics, "brake_days": 0.0}
            equity[AlwaysLong().name] = long_res.equity
            r = long_res.returns
            span = (f"{', '.join(data)} | {r.index[0]:%Y-%m-%d} - {r.index[-1]:%Y-%m-%d} "
                    f"({len(r)} kereskedési nap)")
        full[brake.name] = {**br_res.metrics, "brake_days": brake_share(br_res)}
        full[ScaledLong(level, label).name] = {**pl_res.metrics, "brake_days": 0.0}
        equity[brake.name] = br_res.equity
        equity[ScaledLong(level, label).name] = pl_res.equity

        rows = []
        for t, df in data.items():
            ml = run_backtest({t: df}, AlwaysLong(), trade_start=start, **kw).metrics
            mb = run_backtest({t: df}, brake, trade_start=start, **kw).metrics
            rows.append({"model": label, "ticker": t,
                         "long_return": ml["total_return"], "brake_return": mb["total_return"],
                         "long_max_dd": ml["max_drawdown"], "brake_max_dd": mb["max_drawdown"],
                         "long_sortino": ml["sortino"], "brake_sortino": mb["sortino"]})
        per_ticker.append(pd.DataFrame(rows))

        if not args.no_walk_forward:
            try:
                wf = walk_forward_backtest(
                    data, lambda prm, lb=label: brake_from_config(cfg, lb, **prm), grid, start,
                    method=v.get("method", "walk_forward"), train_size=int(v.get("train_size", 120)),
                    test_size=int(v.get("test_size", 40)), gap=int(v.get("gap", 1)),
                    expanding=bool(v.get("expanding", True)), n_splits=int(v.get("n_splits", 3)),
                    score=score, **kw)
            except ValueError as e:
                print(f"[vészfék] {label} walk-forward: {e}")
                continue
            if AlwaysLong().name not in wf_sum:
                wf_sum[AlwaysLong().name] = wf.benchmark_metrics
            wf_sum[brake.name] = {**wf.metrics, "_folds": wf.folds}
            wf.folds.to_csv(out_dir / f"brake_walkforward_folds_{mk}.csv", index=False)

    if not full:
        print("[vészfék] Nincs használható adat.")
        return 1

    c = kw["costs"]
    print(f"\n[vészfék] {span}")
    sc = float(b.get("scale", 0.0))
    what = "a pozíció lezárva" if sc == 0 else f"a pozíció {sc:g}-szerese"
    print(f"Fék: hangulat z < -{b.get('brake_z', 1.5)} -> {what}, "
          f"felenged z > {b.get('release_z', 0.0)} felett. Költség oldalanként "
          f"{c.per_side_rate * 1e4:g} bp, végrehajtás a t+1 nyitón.\n")
    print("1) Teljes időszak, alapparaméterekkel:")
    print(_table(full, ROWS).to_string())

    pt = pd.concat(per_ticker, ignore_index=True)
    pt.to_csv(out_dir / "brake_per_ticker.csv", index=False)
    print("\nTickerenként külön futtatva (azonos szabályok):")
    for label, g in pt.groupby("model", sort=False):
        dd_better = int((g["brake_max_dd"] > g["long_max_dd"]).sum())
        so_better = int((g["brake_sortino"] > g["long_sortino"]).sum())
        print(f"  {label}: kisebb Max Drawdown {dd_better} / {len(g)}, jobb Sortino "
              f"{so_better} / {len(g)} tickeren.")

    pd.DataFrame(equity).to_csv(out_dir / "brake_equity.csv")

    if wf_sum:
        print(f"\n2) Walk-forward (out-of-sample), a fék paraméterét a tanuló szakaszon "
              f"választja ({score} szerint), rács: "
              f"{', '.join(f'{k}={vals}' for k, vals in grid.items()) or '-'}:")
        print(_table(wf_sum, WF_ROWS).to_string())
        for name, m in wf_sum.items():
            if "_folds" in m:
                f = m["_folds"]
                print(f"  {name}: választott paraméter szakaszonként: {' | '.join(f['params'])}; "
                      f"{m['folds_beating_benchmark']} / {m['n_folds']} szakaszban nagyobb a hozam.")

    print("\nÉrtelmezés:")
    base = full[AlwaysLong().name]
    for name, m in full.items():
        if not name.startswith("Vészfék"):
            continue
        lbl = name[len("Vészfék ("):-1]
        pl = full.get(f"Azonos kitettségű long ({lbl})", {})
        line = (f"  {name}: Max Drawdown {_fmt(m['max_drawdown'], 'pct')} "
                f"(mindig long {_fmt(base['max_drawdown'], 'pct')}), hozam "
                f"{_fmt(m['total_return'], 'pct')} (mindig long {_fmt(base['total_return'], 'pct')}).")
        if m["max_drawdown"] <= base["max_drawdown"]:
            line += " A fék nem csökkentette a visszaesést."
        if pl:
            dd_b = m["max_drawdown"] > pl["max_drawdown"]
            so_b = m["sortino"] > pl["sortino"]
            if dd_b and so_b:
                line += (" Az azonos kitettségű longnál is jobb (Max Drawdown és Sortino): "
                         "itt a hírek valóban hozzátettek.")
            elif not dd_b and not so_b:
                line += (" Az azonos kitettségű long viszont jobb vagy ugyanolyan: a hatás a "
                         "kisebb pozícióból jön, nem a hírekből.")
            else:
                line += (" Az azonos kitettségű longhoz képest vegyes (egyik mutatóban jobb, "
                         "a másikban nem): nincs egyértelmű hír-hatás.")
        print(line)
    print("  Kb. 1 év hír, kevés erős negatív epizód: az eredmény bizonytalan, nem bizonyíték.")
    print(f"\nKimenet: {out_dir / 'brake_equity.csv'}, {out_dir / 'brake_per_ticker.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
