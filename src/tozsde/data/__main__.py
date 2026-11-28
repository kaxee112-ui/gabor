"""Élő letöltés parancssorból (a cache-t használja és tölti).

    python -m tozsde.data                     # árfolyam + hírek a config tickereire
    python -m tozsde.data --no-news           # csak árfolyam (nem fogyaszt AV kvótát)
    python -m tozsde.data --tickers AAPL --news-start 2026-11-01
"""
from __future__ import annotations

import argparse
import logging

from ..config import load_config
from .alphavantage import AlphaVantageError
from .factory import news_provider_from_config, price_provider_from_config


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    d = cfg["data"]
    p = argparse.ArgumentParser(description="Árfolyam- és hírletöltés (cache-elve).")
    p.add_argument("--tickers", nargs="+", default=d["tickers"])
    p.add_argument("--start", default=d["start"])
    p.add_argument("--end", default=d.get("end"))
    p.add_argument("--news-start", default=d.get("news", {}).get("start", d["start"]),
                   help="hírek kezdete (az AV régi hírekből keveset ad)")
    p.add_argument("--no-news", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    prices = price_provider_from_config(cfg)
    for t in args.tickers:
        df = prices.get_prices(t, args.start, args.end, d.get("interval", "1d"))
        print(f"[ár]  {t}: {len(df)} bar, {df.index[0]} .. {df.index[-1]}")

    if args.no_news:
        return 0
    news = news_provider_from_config(cfg)
    for t in args.tickers:
        try:
            df = news.get_news(t, args.news_start, args.end)
        except AlphaVantageError as e:
            print(f"[hír] {t}: HIBA - {e}")
            return 1
        span = f"{df['published_at'].iloc[0]} .. {df['published_at'].iloc[-1]}" if len(df) else "-"
        print(f"[hír] {t}: {len(df)} hír, {span}")
    print(f"Alpha Vantage élő lekérések ebben a futásban: {news.requests_made}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
