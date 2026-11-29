"""Backtest parancssorból: hír-hangulat stratégia vs. "mindig long", azonos szabályokkal.

    python -m tozsde.backtest                  # config tickerei és beállításai
    python -m tozsde.backtest --tickers AAPL   # csak egy ticker
    python -m tozsde.backtest --model finbert  # FinBERT-hangulattal

Több tickernél tickerenkénti bontást is ad (minden ticker külön, ugyanazokkal a
szabályokkal): így látszik, hány részvényen verte a jel a "mindig long"-ot.

A letöltött / cache-elt árfolyamot és híreket használja (ami nincs meg, azt
letölti). Az eredményt a data_cache/backtest_*.csv fájlokba is kiírja.
Döntéstámogató eszköz: a múltbeli eredmény nem garancia a jövőre.
"""
from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

import pandas as pd

from ..config import PROJECT_ROOT, load_config
from ..nlp import sentiment_model_from_config
from ..nlp.pipeline import MODELS
from .engine import run_backtest
from .factory import backtest_kwargs_from_config, strategy_from_config
from .pipeline import load_sentiment_data
from .strategies import AlwaysLong

ROWS = [  # (kulcs, magyar név, formátum)
    ("total_return", "Teljes hozam (nettó)", "pct"),
    ("gross_total_return", "Teljes hozam költség előtt", "pct"),
    ("cagr", "Évesített hozam (CAGR)", "pct"),
    ("sharpe", "Sharpe", "num"),
    ("sortino", "Sortino", "num"),
    ("max_drawdown", "Max Drawdown", "pct"),
    ("profit_factor", "Profit Factor", "num"),
    ("exposure", "Átlagos kitettség", "pct"),
    ("cost_drag_annual", "Költség / év", "pct"),
    ("n_trades", "Kötések száma", "int"),
    ("open_trades", "  ebből még nyitott", "int"),
    ("win_rate", "Nyerő kötések aránya (nyitott is)", "pct"),
    ("stop_exits", "Stop / take-profit kilépés", "int"),
    ("drawdown_stops", "DD-vészfék kioldás", "int"),
    ("final_equity", "Záró tőke", "money"),
]


def model_tag(model_name: str) -> str:
    """Rövid fájlnév-rész a modellnévből, pl. 'finbert:ProsusAI/finbert:len256' -> 'finbert'."""
    return "".join(c if c.isalnum() else "_" for c in model_name.split(":")[0]) or "model"


def _fmt(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, float) and math.isinf(v):
        return "végtelen"
    return {"pct": f"{v * 100:.2f}%", "num": f"{v:.2f}", "int": f"{int(v)}",
            "money": f"{v:,.0f}".replace(",", " ")}[kind]


def comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    return pd.DataFrame({name: [_fmt(m.get(k), kind) for k, _, kind in ROWS]
                         for name, m in results.items()},
                        index=[label for _, label, _ in ROWS])


PER_TICKER_COLS = [("total_return", "pct"), ("sharpe", "num"), ("max_drawdown", "pct"),
                   ("n_trades", "int")]


def per_ticker_results(data: dict, strategies, trade_start, kw: dict) -> pd.DataFrame:
    """Minden tickert külön futtat (azonos költség- és kockázati szabályokkal).

    Nyers számokat ad vissza (CSV-be is így megy); a kiíráshoz `_fmt` formáz.
    """
    rows = []
    for t, df in data.items():
        row = {"ticker": t, "news_per_day": float(df["news_count"].mean())}
        for s in strategies:
            m = run_backtest({t: df}, s, trade_start=trade_start, **kw).metrics
            for k, _ in PER_TICKER_COLS:
                row[f"{s.name}|{k}"] = m.get(k)
        rows.append(row)
    return pd.DataFrame(rows).set_index("ticker")


def main(argv: list[str] | None = None, cfg: dict | None = None) -> int:
    cfg = cfg or load_config()
    d = cfg["data"]
    p = argparse.ArgumentParser(description="Hír-hangulat backtest költségekkel, look-ahead nélkül.")
    p.add_argument("--tickers", nargs="+", default=d["tickers"])
    p.add_argument("--model", choices=MODELS, default=None)
    p.add_argument("--news-start", default=None)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    model = sentiment_model_from_config(cfg, args.model)
    data, trade_start = load_sentiment_data(cfg, args.tickers, model, args.news_start)
    if not data or trade_start is None:
        print("[backtest] Nincs használható adat.")
        return 1

    kw = backtest_kwargs_from_config(cfg)
    strategy = strategy_from_config(cfg)
    res = {s.name: run_backtest(data, s, trade_start=trade_start, **kw)
           for s in (strategy, AlwaysLong())}
    main_res = res[strategy.name]

    first, last = main_res.returns.index[0], main_res.returns.index[-1]
    print(f"\n[backtest] {', '.join(data)} | {first:%Y-%m-%d} - {last:%Y-%m-%d} "
          f"({len(main_res.returns)} kereskedési nap) | modell: {model.name}")
    c = kw["costs"]
    print(f"Költség oldalanként: jutalék {c.commission_bps:g} bp + fél spread "
          f"{c.spread_bps / 2:g} bp + slippage {c.slippage_bps:g} bp = {c.per_side_rate * 1e4:g} bp. "
          "Végrehajtás: a t napi jel a t+1 nyitón.")
    print(comparison_table({n: r.metrics for n, r in res.items()}).to_string())

    out_dir = Path(d.get("cache_dir", "data_cache"))
    out_dir = out_dir if out_dir.is_absolute() else PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    eq = pd.DataFrame({n: r.equity for n, r in res.items()})
    tag = model_tag(model.name)  # modellenként külön fájl, hogy ne írják felül egymást
    eq.to_csv(out_dir / f"backtest_equity_{tag}.csv")
    main_res.trades.to_csv(out_dir / f"backtest_trades_{tag}.csv", index=False)
    print(f"\nTőkegörbe: {out_dir / f'backtest_equity_{tag}.csv'}")
    print(f"Kötések:   {out_dir / f'backtest_trades_{tag}.csv'}")

    if len(data) > 1:
        strats = (strategy, AlwaysLong())
        pt = per_ticker_results(data, strats, trade_start, kw)
        pt.to_csv(out_dir / f"backtest_per_ticker_{tag}.csv")
        show = pd.DataFrame(index=pt.index)
        show["hír/nap"] = [f"{x:.0f}" for x in pt["news_per_day"]]
        for s in strats:
            for k, kind in PER_TICKER_COLS:
                show[f"{s.name} {k}"] = [_fmt(x, kind) for x in pt[f"{s.name}|{k}"]]
        beat = int((pt[f"{strategy.name}|sharpe"] > pt[f"{AlwaysLong().name}|sharpe"]).sum())
        print("\nTickerenként külön futtatva (azonos szabályok; egy ticker legfeljebb "
              f"{kw['limits'].max_position_weight:.0%}-os súllyal, ezért a hozamok kisebbek):"
              if hasattr(kw.get("limits"), "max_position_weight") else
              "\nTickerenként külön futtatva (azonos szabályok):")
        print(show.to_string())
        print(f"A hangulat-stratégia Sharpe-ja {beat} / {len(pt)} tickeren jobb a "
              "'mindig long'-énál.")
        print(f"Tickerenkénti bontás: {out_dir / f'backtest_per_ticker_{tag}.csv'}")

    print("\nA legutóbbi jelzés (a következő nyitóra; döntéstámogatás, nem utasítás):")
    for t, df in data.items():
        z = strategy.zscore(df).iloc[-1]
        sig = main_res.signals[t].iloc[-1]
        ok = bool(strategy.reliable(df).iloc[-1])
        word = {1.0: "LONG", 0.0: "nincs pozíció", -1.0: "SHORT"}[float(sig)]
        print(f"  {t}: {word} (z = {z:.2f}, {int(df['news_count'].iloc[-1] or 0)} hír, "
              f"{'megbízható' if ok else 'MEGBÍZHATATLAN, az előző állapot marad'}) "
              f"[{df.index[-1]:%Y-%m-%d}]")

    s_m, b_m = main_res.metrics, res[AlwaysLong().name].metrics
    print("\nÉrtelmezés:")
    if s_m["total_return"] <= 0:
        print("  A hangulat-stratégia költségek után NEM nyereséges ezen az időszakon.")
    if s_m["sharpe"] > b_m["sharpe"] and s_m["total_return"] > 0:
        print("  A hangulat-stratégia költségek után nyereséges, és a Sharpe-ja jobb a "
              "'mindig long'-nál ezen az időszakon.")
    elif not s_m["sharpe"] > b_m["sharpe"]:
        print("  A hangulat-stratégia nem jobb a 'mindig long'-nál (Sharpe): a jelnek itt "
              "nincs kimutatható hozzáadott értéke.")
    print("  Kb. 1 év hír ez, egy időszak: egyetlen backtest nem bizonyíték. A következő "
          "lépés a walk-forward értékelés (több, előre nem látott szakasz).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
