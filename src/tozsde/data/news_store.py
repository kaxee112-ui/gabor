"""Növekményes hírtár: a napi jelentéshez minden nap csak az új híreket tölti le.

Miért kell: a sima hír-cache kulcsa a kezdőnapot is tartalmazza, ami alapból
"ma - 365 nap", vagyis minden nap más. Így egy reggeli futás az egész évet
újratöltené (10 tickernél kb. egy óra). A hírtár tickerenként egy fájlban
gyűjti a híreket, és csak a hiányzó szakaszt kéri le:
    * a végén mindig az utolsó ismert nap előtti naptól mától (a késve
      megjelenő hírek miatt az utolsó 1-2 napot újra lekéri);
    * az elején csak akkor, ha korábbi kezdőnapot kérünk, mint ami megvan.

Első induláskor a data_cache/-ben lévő korábbi (teljes éves) hírletöltésekből
tölti fel magát, ha talál ilyet, így az első futás sem tart sokáig.

Look-ahead: a hírek `published_at`-je a valódi publikálási idő; a tár csak
tárolja őket, az időhelyes illesztés továbbra is az nlp.align dolga.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import pandas as pd

from .base import NEWS_COLUMNS, NewsProvider

log = logging.getLogger(__name__)

STORE_VERSION = 1


class NewsStore:
    """Tickerenkénti, bővülő hírtár egy (cache nélküli) hírforrás elé.

    provider: a letöltő; a saját cache-ét a tár kikapcsolja, hogy tényleg
              letöltsön (a tár maga a cache).
    keep_days: ennél régebbi híreket nem őriz meg (a fájl ne nőjön végtelenül).
    refetch_days: a tár végéből ennyi napot mindig újra lekér.
    """

    def __init__(self, provider: NewsProvider, store_dir: str | Path, name: str = "finnhub",
                 timezone: str = "America/New_York", keep_days: int = 400,
                 refetch_days: int = 1, seed_dir: str | Path | None = None):
        if hasattr(provider, "cache"):
            provider.cache = None
        self.provider = provider
        self.store_dir = Path(store_dir)
        self.name = "".join(c if c.isalnum() else "_" for c in name)
        self.timezone = timezone
        self.keep_days = int(keep_days)
        self.refetch_days = int(refetch_days)
        self.seed_dir = Path(seed_dir) if seed_dir is not None else None
        self.downloads: list[tuple[str, str, str | None]] = []  # (ticker, from, to) naplója

    # -- fájlkezelés -------------------------------------------------------
    def path(self, ticker: str) -> Path:
        safe = "".join(c if c.isalnum() else "_" for c in ticker.upper())
        return self.store_dir / f"news_store_{self.name}_{safe}.pkl"

    def _load(self, ticker: str) -> dict[str, Any] | None:
        p = self.path(ticker)
        if not p.exists():
            return self._seed(ticker)
        with open(p, "rb") as f:
            st = pickle.load(f)
        return st if st.get("version") == STORE_VERSION else None

    def _save(self, ticker: str, st: dict[str, Any]) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        p = self.path(ticker)
        tmp = p.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(st, f)
        tmp.replace(p)  # atomikus csere

    def _seed(self, ticker: str) -> dict[str, Any] | None:
        """Kezdőállapot a korábbi teljes letöltésekből (news_fh_*.pkl), ha van.
        A legfrissebb hírt tartalmazó, ehhez a tickerhez tartozó fájlt választja."""
        if self.seed_dir is None or not self.seed_dir.exists():
            return None
        best = None
        for p in self.seed_dir.glob("news_fh_*.pkl"):
            try:
                df = pd.read_pickle(p)
            except Exception:  # noqa: BLE001 - sérült / idegen fájl: kihagyjuk
                continue
            if not isinstance(df, pd.DataFrame) or df.empty or "ticker" not in df.columns:
                continue
            if str(df["ticker"].iloc[0]).upper() != ticker.upper():
                continue
            last = df["published_at"].max()
            if best is None or last > best[0]:
                best = (last, df)
        if best is None:
            return None
        df = best[1]
        days = df["published_at"].dt.tz_convert(self.timezone).dt.tz_localize(None).dt.normalize()
        log.info("%s: hírtár feltöltve egy korábbi letöltésből (%d hír).", ticker, len(df))
        return {"version": STORE_VERSION, "news": df.reset_index(drop=True),
                "from": days.min(), "to": days.max()}

    # -- nyilvános API -------------------------------------------------------
    def get_news(self, ticker: str, start: str, end: str | None = None,
                 today: pd.Timestamp | None = None) -> pd.DataFrame:
        """Hírek [start, end] napok között; a hiányzó szakaszt letölti és eltárolja."""
        today = (today if today is not None else pd.Timestamp.now(tz=self.timezone))
        today = pd.Timestamp(today).tz_localize(None).normalize() if pd.Timestamp(today).tzinfo is None \
            else pd.Timestamp(today).tz_convert(self.timezone).tz_localize(None).normalize()
        d0 = pd.Timestamp(start).tz_localize(None).normalize()
        d1 = today if end is None else min(pd.Timestamp(end).tz_localize(None).normalize(), today)

        st = self._load(ticker)
        parts = []
        if st is None:
            parts.append(self._fetch(ticker, d0, d1))
            lo, hi = d0, d1
        else:
            parts.append(st["news"])
            lo, hi = st["from"], st["to"]
            if d0 < lo:
                parts.append(self._fetch(ticker, d0, lo))
                lo = d0
            if d1 > hi - pd.Timedelta(days=self.refetch_days):
                f0 = max(hi - pd.Timedelta(days=self.refetch_days), d0)
                parts.append(self._fetch(ticker, f0, d1))
                hi = max(hi, d1)

        news = self._merge(parts)
        keep_from = today - pd.Timedelta(days=self.keep_days)
        if lo < keep_from:
            news = news[news["published_at"] >= keep_from.tz_localize(self.timezone)]
            lo = keep_from
        self._save(ticker, {"version": STORE_VERSION, "news": news, "from": lo, "to": hi})

        lo_ts = d0.tz_localize(self.timezone)
        hi_ts = (d1 + pd.Timedelta(days=1)).tz_localize(self.timezone)
        ts = news["published_at"]
        return news[(ts >= lo_ts) & (ts < hi_ts)].reset_index(drop=True)

    def _fetch(self, ticker: str, d0: pd.Timestamp, d1: pd.Timestamp) -> pd.DataFrame:
        a, b = d0.strftime("%Y-%m-%d"), d1.strftime("%Y-%m-%d")
        self.downloads.append((ticker, a, b))
        log.info("%s: hírek letöltése %s .. %s", ticker, a, b)
        return self.provider.get_news(ticker, a, b)

    def _merge(self, parts: list[pd.DataFrame]) -> pd.DataFrame:
        parts = [p for p in parts if p is not None and len(p)]
        if not parts:
            empty = pd.DataFrame(columns=NEWS_COLUMNS)
            empty["published_at"] = pd.Series(pd.DatetimeIndex([], tz=self.timezone))
            return empty
        df = pd.concat(parts, ignore_index=True)
        key = df["url"].fillna("").astype(str)
        if "fh_id" in df.columns:
            key = key.where(key != "", df["fh_id"].astype(str))
        key = key.where(key != "", df["published_at"].astype(str) + df["headline"].astype(str))
        # a később letöltött példány marad (frissebb adat ugyanarról a hírről)
        df = df[~key.duplicated(keep="last")]
        return df.sort_values("published_at", kind="stable").reset_index(drop=True)
