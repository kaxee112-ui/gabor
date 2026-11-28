"""Hír-hangulat számítása parancssorból (a letöltött / cache-elt adatokból).

    python -m tozsde.nlp                   # config tickerei, config modellje (alap: VADER)
    python -m tozsde.nlp --model finbert   # FinBERT (pip install -e ".[finbert]" kell)
    python -m tozsde.nlp --tickers AAPL --show 15

Tickerenként a data_cache/sentiment_daily_<TICKER>_<modell>.csv fájlba írja a
napi táblát (ár + news_count, sentiment_mean, sentiment_ewm), és kiírja az
utolsó napokat. Ez döntéstámogató jelzés, nem kereskedési utasítás.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from ..config import PROJECT_ROOT, load_config
from ..data import default_news_start, news_provider_from_config, price_provider_from_config
from .pipeline import MODELS, build_sentiment_features, sentiment_model_from_config
from .quality import news_coverage_report


def main(argv: list[str] | None = None, cfg: dict | None = None) -> int:
    cfg = cfg or load_config()
    d = cfg["data"]
    p = argparse.ArgumentParser(description="Napi hír-hangulat számítása (look-ahead nélkül).")
    p.add_argument("--tickers", nargs="+", default=d["tickers"])
    p.add_argument("--model", choices=MODELS, default=None)
    p.add_argument("--news-start", default=None)
    p.add_argument("--show", type=int, default=10, help="ennyi utolsó napot ír ki")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    model = sentiment_model_from_config(cfg, args.model)
    prices_p = price_provider_from_config(cfg)
    news_p = news_provider_from_config(cfg)
    news_start = args.news_start or default_news_start(cfg)
    out_dir = Path(d.get("cache_dir", "data_cache"))
    out_dir = out_dir if out_dir.is_absolute() else PROJECT_ROOT / out_dir
    failures = 0
    for t in args.tickers:
        try:
            prices = prices_p.get_prices(t, news_start, d.get("end"), d.get("interval", "1d"))
            news = news_p.get_news(t, news_start, d.get("end"))
            t0 = time.perf_counter()
            feat = build_sentiment_features(prices, news, model, cfg)
            secs = time.perf_counter() - t0
        except Exception as e:  # noqa: BLE001 - tickerenként jelzünk, és megyünk tovább
            failures += 1
            print(f"[hangulat] {t}: HIBA: {e}")
            continue
        safe_name = "".join(c if c.isalnum() else "_" for c in model.name)
        path = out_dir / f"sentiment_daily_{t.upper()}_{safe_name}.csv"
        out_dir.mkdir(parents=True, exist_ok=True)
        feat.to_csv(path)
        covered = feat["news_count"].notna()
        print(f"\n[hangulat] {t}: {len(news)} hír, {int(covered.sum())} kereskedési nap, "
              f"{secs:.1f} mp ({model.name}) -> {path}")
        cap = cfg.get("nlp", {}).get("quality", {}).get("cap_count", 200)
        print("Havi hírlefedettség (hirtelen visszaesés vagy capped_days > 0 = hiányos adat):")
        print(news_coverage_report(news, cap_count=cap).to_string())
        unreliable = int((covered & ~feat["sentiment_reliable"].astype(bool)).sum())
        print(f"Megbízhatatlan hangulatú napok (nincs hír / gyanúsan kevés / csonkolt): {unreliable}")
        cols = ["close", "news_count", "sentiment_mean", "sentiment_ewm", "sentiment_reliable"]
        print(feat[cols].tail(args.show).round(3).to_string())
    print("\nEmlékeztető: a hangulat csak egy jelzés a sok közül; jutalék, spread és "
          "slippage nélkül semmilyen stratégia eredménye nem értelmezhető.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
