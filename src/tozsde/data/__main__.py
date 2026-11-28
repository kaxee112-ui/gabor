"""Élő letöltés parancssorból (a cache-t használja és tölti).

    python -m tozsde.data                     # árfolyam + hírek a config tickereire
    python -m tozsde.data --no-news           # csak árfolyam
    python -m tozsde.data --tickers AAPL --news-start 2026-06-01
    python -m tozsde.data --news-provider alphavantage   # csak prémium AV kulccsal

Egy ticker hibája nem állítja le a többit. Kvóta- vagy jogosultsági hibánál
(ami minden tickerre ugyanígy jönne) az adott forrásból nem kérünk tovább.
Kilépési kód: 0 = minden rendben, 1 = volt hiba (a kimenet felsorolja).
"""
from __future__ import annotations

import argparse
import logging

from ..config import load_config
from .base import AccessDeniedError, DataSourceError, RateLimitError
from .factory import (NEWS_PROVIDERS, default_news_start, news_provider_from_config,
                      price_provider_from_config)


def main(argv: list[str] | None = None, cfg: dict | None = None) -> int:
    cfg = cfg or load_config()
    d = cfg["data"]
    p = argparse.ArgumentParser(description="Árfolyam- és hírletöltés (cache-elve).")
    p.add_argument("--tickers", nargs="+", default=d["tickers"])
    p.add_argument("--start", default=d["start"])
    p.add_argument("--end", default=d.get("end"))
    p.add_argument("--news-start", default=None,
                   help="hírek kezdete (alap: data.news.start, vagy ma - 365 nap)")
    p.add_argument("--news-provider", choices=NEWS_PROVIDERS, default=None)
    p.add_argument("--no-news", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    failures: list[str] = []
    prices = price_provider_from_config(cfg)
    for t in args.tickers:
        try:
            df = prices.get_prices(t, args.start, args.end, d.get("interval", "1d"))
        except Exception as e:  # noqa: BLE001 - tickerenként jelezzük, és megyünk tovább
            failures.append(f"[ár]  {t}: {e}")
            print(failures[-1])
            continue
        print(f"[ár]  {t}: {len(df)} bar, {df.index[0]} .. {df.index[-1]}")

    if not args.no_news:
        news = news_provider_from_config(cfg, args.news_provider)
        news_start = args.news_start or default_news_start(cfg)
        name = type(news).__name__
        for i, t in enumerate(args.tickers):
            try:
                df = news.get_news(t, news_start, args.end)
            except (RateLimitError, AccessDeniedError) as e:
                failures.append(f"[hír] {t}: {e}")
                print(failures[-1])
                rest = args.tickers[i + 1:]
                if rest:
                    print(f"[hír] {name}: ez a hiba a többi tickerre is vonatkozna, "
                          f"kihagyva: {', '.join(rest)}")
                break
            except DataSourceError as e:
                failures.append(f"[hír] {t}: {e}")
                print(failures[-1])
                continue
            span = (f"{df['published_at'].iloc[0]} .. {df['published_at'].iloc[-1]}"
                    if len(df) else "-")
            print(f"[hír] {t}: {len(df)} hír, {span}")
        print(f"{name} élő lekérések ebben a futásban: {news.requests_made}")

    if failures:
        print(f"\n{len(failures)} hiba történt:")
        for f in failures:
            print("  " + f)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
