"""Napi döntéstámogató jelentés parancssorból.

    python -m tozsde.report                  # config tickerei, VADER
    python -m tozsde.report --open           # utána megnyitja a böngészőben
    python -m tozsde.report --tickers AAPL MSFT

Kimenet: jelentesek/jelentes_<dátum>.html (böngészőben olvasható) és .txt,
valamint a rövid szöveges változat a képernyőre. Csak az új híreket tölti le
(data_cache/news_store_*.pkl), így a napi futás pár perc.
Döntéstámogatás: a vétel / eladás ajánlás tájékoztató, nem garancia.
"""
from __future__ import annotations

import argparse
import logging
import webbrowser
from pathlib import Path

import pandas as pd

from ..backtest import strategy_from_config
from ..backtest.__main__ import model_tag
from ..config import PROJECT_ROOT, load_config, new_tickers, own_tickers
from ..data import NewsStore, news_provider_from_config, price_provider_from_config
from ..nlp import build_sentiment_features, sentiment_model_from_config
from ..nlp.pipeline import MODELS, score_news
from .daily import (TickerReport, build_ticker_report, load_past_results, order_reports,
                    render_html, render_text, report_settings)


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def collect_reports(cfg: dict, tickers: list[str], now: pd.Timestamp,
                    model_name: str | None = None):
    """Tickerenként lefuttatja a jelentés számításait (árfolyam, hírek, hangulat).

    Visszaad: (reports, model, strategy, news_name). A napi jelentés és a
    böngészős felület becslése is ezt használja.
    """
    d = cfg["data"]
    rs = report_settings(cfg)
    own = own_tickers(cfg)
    new = new_tickers(cfg)
    tz = d["timezone"]
    cache_dir = _abs(d.get("cache_dir", "data_cache"))
    model = sentiment_model_from_config(cfg, model_name)
    strategy = strategy_from_config(cfg)
    prices_p = price_provider_from_config(cfg)
    news_name = d.get("news", {}).get("provider", "finnhub")
    store = NewsStore(news_provider_from_config(cfg), cache_dir, name=news_name, timezone=tz,
                      seed_dir=cache_dir if news_name == "finnhub" else None)
    news_start = (now - pd.Timedelta(days=int(rs["news_days"]))).strftime("%Y-%m-%d")
    price_start = (now - pd.Timedelta(days=int(rs["price_days"]))).strftime("%Y-%m-%d")
    past = load_past_results(cache_dir / f"backtest_per_ticker_{model_tag(model.name)}.csv")
    text_fields = cfg.get("nlp", {}).get("text_fields", ("headline", "summary"))

    reports: list[TickerReport] = []
    for t in tickers:
        try:
            prices = prices_p.get_prices(t, price_start, d.get("end"), d.get("interval", "1d"))
            news = store.get_news(t, news_start, d.get("end"), today=now)
            recent = prices[prices.index >= pd.Timestamp(news_start, tz=tz)]
            feat = build_sentiment_features(recent, news, model, cfg)
            scored = score_news(news, model, text_fields)
            r = build_ticker_report(t, prices, feat, scored, strategy, now, cfg,
                                    past.get(t.upper()))
            r.own, r.new = t.upper() in own, t.upper() in new
            reports.append(r)
            print(f"[jelentés] {t}: kész ({len(news)} hír az elmúlt {rs['news_days']} napból)")
        except Exception as e:  # noqa: BLE001 - egy ticker hibája ne állítsa le a többit
            print(f"[jelentés] {t}: HIBA: {e}")
            reports.append(TickerReport(t, {}, {}, error=str(e), own=t.upper() in own,
                                         new=t.upper() in new))
    return reports, model, strategy, news_name


def main(argv: list[str] | None = None, cfg: dict | None = None,
         now: pd.Timestamp | None = None) -> int:
    cfg = cfg or load_config()
    d = cfg["data"]
    rs = report_settings(cfg)
    p = argparse.ArgumentParser(description="Napi döntéstámogató jelentés (nem kereskedési jelzés).")
    own = own_tickers(cfg)
    default = list(dict.fromkeys(own + [str(t).upper() for t in d["tickers"]]))
    p.add_argument("--tickers", nargs="+", default=default)
    p.add_argument("--model", choices=MODELS, default=None)
    p.add_argument("--out", default=rs.get("out_dir", "jelentesek"))
    p.add_argument("--open", action="store_true", help="a kész HTML-t megnyitja a böngészőben")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("yfinance").setLevel(logging.WARNING)

    tz = d["timezone"]
    now = now if now is not None else pd.Timestamp.now(tz=tz)
    reports, model, strategy, news_name = collect_reports(cfg, args.tickers, now, args.model)
    html_path = write_report(cfg, reports, model, strategy, news_name, now, args.out)
    if html_path is None:
        return 1
    if args.open:
        webbrowser.open(html_path.as_uri())
    return 0


def write_report(cfg: dict, reports: list[TickerReport], model, strategy, news_name: str,
                 now: pd.Timestamp, out: str | Path | None = None, advice: dict | None = None) -> Path | None:
    """A kész számításokból megírja a HTML és TXT jelentést. Hiba esetén None.
    advice: a Kereskedőpult becslése (vétel / eladás ajánlott / tartás), ha van."""
    rs = report_settings(cfg)
    reports = order_reports(reports)
    ok = [r for r in reports if not r.error]
    if not ok:
        print("[jelentés] Egyik részvényhez sem sikerült adatot szerezni.")
        return None
    local = now.tz_convert(rs["local_timezone"])
    price_date = max(r.price["date"] for r in ok)
    header = {
        "date": f"{local:%Y-%m-%d}",
        "generated": f"{local:%Y-%m-%d %H:%M} ({rs['local_timezone'].split('/')[-1]} idő)",
        "price_date": f"{price_date:%Y-%m-%d}",
        "model": model.name.split(":")[0],
        "note": list(rs["backtest_note"]),
        "stop_pct": float(cfg.get("risk", {}).get("stop_loss_pct") or 0.05),
        "atr_mult": float(rs["atr_mult"]),
        "lookback": int(strategy.lookback),
        "change_days": int(rs["change_days"]),
        "news_source": news_name.capitalize(),
        "advice": advice,
        "picks": int(((cfg.get("dashboard") or {}).get("estimate") or {}).get("picks", 3)),
    }
    out_dir = _abs(out or rs.get("out_dir", "jelentesek"))
    out_dir.mkdir(parents=True, exist_ok=True)
    text = render_text(reports, header)
    html_path = out_dir / f"jelentes_{header['date']}.html"
    html_path.write_text(render_html(reports, header), encoding="utf-8")
    (out_dir / f"jelentes_{header['date']}.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"Jelentés: {html_path}")
    return html_path


if __name__ == "__main__":
    raise SystemExit(main())
