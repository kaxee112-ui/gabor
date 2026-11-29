"""Walk-forward értékelés parancssorból.

    python -m tozsde.validation                   # config tickerei és beállításai
    python -m tozsde.validation --tickers AAPL
    python -m tozsde.validation --model finbert

A paramétert minden szakaszban csak a tanuló adaton választja (validation.param_grid),
és a következő, még nem látott szakaszon méri. Az összefűzött out-of-sample eredményt
hasonlítja a "mindig long"-hoz. Kimenet: data_cache/walkforward_*.csv.
Döntéstámogató eszköz: a múltbeli eredmény nem garancia a jövőre.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from ..backtest import backtest_kwargs_from_config, strategy_from_config
from ..backtest.__main__ import _fmt, model_tag
from ..backtest.pipeline import load_sentiment_data
from ..config import PROJECT_ROOT, load_config
from ..nlp import sentiment_model_from_config
from ..nlp.pipeline import MODELS
from .evaluate import walk_forward_backtest

SUMMARY_ROWS = [
    ("total_return", "Teljes hozam (nettó)", "pct"),
    ("cagr", "Évesített hozam (CAGR)", "pct"),
    ("sharpe", "Sharpe", "num"),
    ("sortino", "Sortino", "num"),
    ("max_drawdown", "Max Drawdown", "pct"),
    ("profit_factor", "Profit Factor", "num"),
]


def main(argv: list[str] | None = None, cfg: dict | None = None) -> int:
    cfg = cfg or load_config()
    d, v = cfg["data"], cfg.get("validation", {})
    p = argparse.ArgumentParser(description="Walk-forward értékelés (out-of-sample), költségekkel.")
    p.add_argument("--tickers", nargs="+", default=d["tickers"])
    p.add_argument("--model", choices=MODELS, default=None)
    p.add_argument("--news-start", default=None)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    model = sentiment_model_from_config(cfg, args.model)
    data, eval_start = load_sentiment_data(cfg, args.tickers, model, args.news_start,
                                           prefix="[walk-forward]")
    if not data or eval_start is None:
        print("[walk-forward] Nincs használható adat.")
        return 1

    grid = v.get("param_grid") or {}
    try:
        wf = walk_forward_backtest(
            data, lambda prm: strategy_from_config(cfg, **prm), grid, eval_start,
            method=v.get("method", "walk_forward"), train_size=int(v.get("train_size", 120)),
            test_size=int(v.get("test_size", 40)), gap=int(v.get("gap", 1)),
            expanding=bool(v.get("expanding", True)), n_splits=int(v.get("n_splits", 3)),
            score=v.get("score", "sharpe"), **backtest_kwargs_from_config(cfg))
    except ValueError as e:
        print(f"[walk-forward] {e}")
        return 1

    m, bm = wf.metrics, wf.benchmark_metrics
    r = wf.oos_returns
    print(f"\n[walk-forward] {', '.join(data)} | modell: {model.name} | "
          f"{v.get('method', 'walk_forward')}, {m['n_folds']} szakasz, "
          f"rács: {', '.join(f'{k}={vals}' for k, vals in grid.items()) or '-'}")
    print(f"Out-of-sample időszak: {r.index[0]:%Y-%m-%d} - {r.index[-1]:%Y-%m-%d} "
          f"({len(r)} kereskedési nap, csak a teszt szakaszok)\n")

    f = wf.folds.copy()
    table = pd.DataFrame({
        "tanuló": [f"{a:%Y-%m-%d}..{b:%Y-%m-%d}" for a, b in zip(f.train_start, f.train_end)],
        "teszt": [f"{a:%Y-%m-%d}..{b:%Y-%m-%d}" for a, b in zip(f.test_start, f.test_end)],
        "választott paraméter": f["params"].to_numpy(),
        "Sharpe tanuló": [_fmt(x, "num") for x in f["train_sharpe"]],
        "Sharpe teszt": [_fmt(x, "num") for x in f["test_sharpe"]],
        "hozam teszt": [_fmt(x, "pct") for x in f["test_return"]],
        "mindig long": [_fmt(x, "pct") for x in f["benchmark_return"]],
        "kötés": f["test_trades"].to_numpy(),
    }, index=pd.Index(f["fold"].to_numpy(), name="szakasz"))
    print(table.to_string())

    print("\nÖsszefűzött out-of-sample eredmény:")
    summ = pd.DataFrame({"Hír-hangulat": [_fmt(m.get(k), t) for k, _, t in SUMMARY_ROWS],
                         "Mindig long": [_fmt(bm.get(k), t) for k, _, t in SUMMARY_ROWS]},
                        index=[label for _, label, _ in SUMMARY_ROWS])
    print(summ.to_string())

    out_dir = Path(d.get("cache_dir", "data_cache"))
    out_dir = out_dir if out_dir.is_absolute() else PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = model_tag(model.name)  # modellenként külön fájl
    wf.folds.to_csv(out_dir / f"walkforward_folds_{tag}.csv", index=False)
    pd.DataFrame({"hir_hangulat": wf.oos_returns, "mindig_long": wf.oos_benchmark}) \
        .to_csv(out_dir / f"walkforward_oos_returns_{tag}.csv")
    print(f"\nSzakaszok: {out_dir / f'walkforward_folds_{tag}.csv'}")
    print(f"Napi out-of-sample hozam: {out_dir / f'walkforward_oos_returns_{tag}.csv'}")

    print("\nÉrtelmezés:")
    gap = m["mean_train_sharpe"] - m["mean_test_sharpe"]
    print(f"  Átlagos Sharpe: tanuló {_fmt(m['mean_train_sharpe'], 'num')}, teszt "
          f"{_fmt(m['mean_test_sharpe'], 'num')}." + (
              " A nagy visszaesés overfittingre utal: a tanuló szakaszon talált "
              "paraméter nem működik új adaton." if gap > 1 else ""))
    print(f"  A teszt szakaszok közül {m['folds_beating_benchmark']} / {m['n_folds']} "
          "verte a 'mindig long'-ot.")
    if m["param_changes"] > 0:
        print(f"  A választott paraméter {m['param_changes']}x változott szakaszról "
              "szakaszra: instabil, a jel nem robusztus.")
    if m["sharpe"] > bm["sharpe"] and m["total_return"] > 0:
        print("  Out-of-sample a hangulat-stratégia költségek után jobb a 'mindig long'-nál.")
    else:
        print("  Out-of-sample a hangulat-stratégia nem jobb a 'mindig long'-nál: a jelnek "
              "ezen az adaton nincs kimutatható hozzáadott értéke.")
    print("  Kb. 1 év hír és néhány szakasz: az eredmény bizonytalan. Több év hír (más "
          "forrás) vagy több ticker kellene a megbízható következtetéshez.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
