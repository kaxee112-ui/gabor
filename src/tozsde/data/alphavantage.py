"""Hírforrás: Alpha Vantage NEWS_SENTIMENT végpont.

Dokumentáció: https://www.alphavantage.co/documentation/#news-sentiment

Look-ahead védelem:
    * `published_at` = az Alpha Vantage `time_published` mezője (a hír
      publikálásának ideje), NEM a letöltés ideje.
    * A `time_published` időzónát a dokumentáció nem rögzíti egyértelműen.
      Alapból New York-i időként értelmezzük: ha valójában UTC, akkor a hírt
      4-5 órával KÉSŐBBRE tesszük a valóságnál, ami konzervatív (nem lát a
      jövőbe). Fordítva (UTC-nek venni, ami valójában ET) look-ahead lenne.
      A config `data.news.source_timezone` kulcsával felülírható.
    * Az AV saját hangulatpontszámait (`av_*` oszlopok) is megtartjuk
      összehasonlításra, de a saját NLP modellünk lesz az elsődleges.

FIGYELEM (2026-11): a NEWS_SENTIMENT ingyenes kulccsal "This is a premium
endpoint" választ ad, csak fizetős csomaggal használható. Ingyenes hírforrás:
`finnhub.py`. Ez a provider akkor kell, ha van prémium Alpha Vantage kulcsod
(config: data.news.provider = "alphavantage").

Kvóta: az ingyenes csomag kb. napi 25 lekérés. Ezért:
    * minden sikeres választ a `data_cache/`-be mentünk,
    * hibás / kvóta-üzenetes választ soha nem cache-elünk,
    * a lapozás felső korlátja `max_pages`.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Protocol

import pandas as pd

from ..config import get_secret
from .base import (NEWS_COLUMNS, AccessDeniedError, DataSourceError, NewsProvider,
                   RateLimitError as _BaseRateLimitError)
from .cache import DataCache, is_closed_period

log = logging.getLogger(__name__)

API_URL = "https://www.alphavantage.co/query"
API_KEY_ENV = "ALPHAVANTAGE_API_KEY"
EXTRA_COLUMNS = ["av_overall_sentiment", "av_ticker_sentiment", "av_relevance"]


class AlphaVantageError(DataSourceError):
    """Az Alpha Vantage hibát vagy figyelmeztetést adott vissza."""


class RateLimitError(AlphaVantageError, _BaseRateLimitError):
    """Elfogyott a napi / percenkénti kvóta."""


class PremiumEndpointError(AlphaVantageError, AccessDeniedError):
    """A végpont (vagy a kért paraméter) csak fizetős kulccsal érhető el.
    Újrapróbálással nem javul, ezért nem is próbáljuk újra."""


class _Session(Protocol):
    def get(self, url: str, params: dict[str, Any], timeout: float) -> Any: ...


class AlphaVantageNewsProvider(NewsProvider):
    """Ticker-specifikus hírek pontos, időzónás publikálási idővel."""

    def __init__(self, api_key: str | None = None,
                 timezone: str = "America/New_York",
                 source_timezone: str = "America/New_York",
                 cache: DataCache | None = None,
                 cache_ttl: str | pd.Timedelta = "24h",
                 limit: int = 1000, max_pages: int = 3,
                 min_relevance: float = 0.0,
                 request_pause: float = 1.5,
                 session: _Session | None = None,
                 timeout: float = 30.0):
        self._api_key = api_key
        self.timezone = timezone
        self.source_timezone = source_timezone
        self.cache = cache
        self.cache_ttl = pd.Timedelta(cache_ttl)
        self.limit = int(limit)
        self.max_pages = int(max_pages)
        self.min_relevance = float(min_relevance)
        self.request_pause = float(request_pause)
        self.timeout = timeout
        self._session = session
        self.requests_made = 0  # hány élő hívás ment ki (kvóta-figyeléshez)

    # -- nyilvános API -------------------------------------------------------
    def get_news(self, ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
        """Hírek [start, end] között, `published_at` szerint növekvő sorrendben."""
        key = None
        if self.cache is not None:
            key = DataCache.make_key("news_av", ticker=ticker, start=start, end=end,
                                     src_tz=self.source_timezone, tz=self.timezone,
                                     limit=self.limit, max_pages=self.max_pages,
                                     min_rel=self.min_relevance)
            ttl = None if is_closed_period(end, self.timezone) else self.cache_ttl
            cached = self.cache.load(key, max_age=ttl)
            if cached is not None:
                log.debug("cache találat: %s %s", ticker, key)
                return cached

        df = self._download(ticker, start, end)
        if key is not None:
            self.cache.save(key, df)
        return df

    # -- letöltés + lapozás ------------------------------------------------
    def _download(self, ticker: str, start: str, end: str | None) -> pd.DataFrame:
        api_key = self._api_key or get_secret(API_KEY_ENV)
        if not api_key:
            raise AlphaVantageError(
                f"Hiányzik a {API_KEY_ENV}. Másold a .env.example-t .env néven, "
                "és írd bele a kulcsot.")

        time_from = self._fmt(pd.Timestamp(start))
        time_to = None if end is None else self._fmt(pd.Timestamp(end) + pd.Timedelta(days=1)
                                                     - pd.Timedelta(minutes=1))
        items: list[dict[str, Any]] = []
        for page in range(self.max_pages):
            params = {"function": "NEWS_SENTIMENT", "tickers": ticker,
                      "time_from": time_from, "sort": "EARLIEST",
                      "limit": self.limit, "apikey": api_key}
            if time_to:
                params["time_to"] = time_to
            feed = self._request(params)
            items.extend(feed)
            if len(feed) < self.limit:
                break  # nincs több oldal
            last = feed[-1].get("time_published", "")[:13]  # YYYYMMDDTHHMM
            if last <= time_from:
                break  # nem halad előre, ne égessük a kvótát
            time_from = last
            if page + 1 == self.max_pages:
                log.warning("%s: elértük a max_pages=%d korlátot, lehet még hír.",
                            ticker, self.max_pages)
            time.sleep(self.request_pause)
        return self.parse_feed(items, ticker)

    def _request(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        if self._session is None:
            import requests
            self._session = requests.Session()
        resp = self._session.get(API_URL, params=params, timeout=self.timeout)
        self.requests_made += 1
        resp.raise_for_status()
        return self.check_payload(resp.json())

    # -- válasz-feldolgozás (tesztelhető, hálózat nélkül) ------------------
    @staticmethod
    def check_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
        """Hibaüzenetek felismerése. Az AV hibánál is HTTP 200-at ad vissza."""
        if "feed" in payload:
            return list(payload["feed"])
        msg = payload.get("Note") or payload.get("Information") or payload.get("Error Message")
        if msg:
            low = str(msg).lower()
            # a prémium üzenetet előbb kell vizsgálni: az is említhet "rate limit"-et
            if "premium endpoint" in low or "premium plan" in low:
                raise PremiumEndpointError(
                    f"Alpha Vantage: prémium végpont, az ingyenes kulcs nem jogosult rá. "
                    f"Használd a Finnhub forrást (data.news.provider: finnhub). Üzenet: {msg}")
            if "rate limit" in low or "per day" in low or "requests per" in low or "frequency" in low:
                raise RateLimitError(f"Alpha Vantage kvóta: {msg}")
            raise AlphaVantageError(f"Alpha Vantage hiba: {msg}")
        raise AlphaVantageError(f"Váratlan válasz, kulcsok: {sorted(payload)}")

    def parse_feed(self, items: list[dict[str, Any]], ticker: str) -> pd.DataFrame:
        """AV `feed` elemek -> NEWS_COLUMNS (+ av_* oszlopok) DataFrame."""
        rows = []
        for it in items:
            ts = next((t for t in it.get("ticker_sentiment", [])
                       if t.get("ticker", "").upper() == ticker.upper()), None)
            relevance = float(ts["relevance_score"]) if ts else float("nan")
            if ts is None or relevance < self.min_relevance:
                continue
            rows.append({
                "published_at": it.get("time_published"),
                "ticker": ticker.upper(),
                "headline": it.get("title", ""),
                "summary": it.get("summary", ""),
                "source": it.get("source", ""),
                "url": it.get("url", ""),
                "av_overall_sentiment": _to_float(it.get("overall_sentiment_score")),
                "av_ticker_sentiment": _to_float(ts.get("ticker_sentiment_score")),
                "av_relevance": relevance,
            })
        cols = NEWS_COLUMNS + EXTRA_COLUMNS
        if not rows:
            empty = pd.DataFrame(columns=cols)
            empty["published_at"] = pd.DatetimeIndex([], tz=self.timezone)
            return empty

        df = pd.DataFrame(rows, columns=cols)
        published = pd.to_datetime(df["published_at"], format="%Y%m%dT%H%M%S", errors="coerce")
        bad = published.isna()
        if bad.any():
            log.warning("%d hír hibás időbélyeggel kihagyva.", int(bad.sum()))
        df = df[~bad].copy()
        df["published_at"] = (published[~bad]
                              .dt.tz_localize(self.source_timezone, ambiguous="NaT",
                                              nonexistent="shift_forward")
                              .dt.tz_convert(self.timezone))
        # téli/nyári óraátállásnál kétértelmű időpont: inkább kihagyjuk
        df = df.dropna(subset=["published_at"])
        df = (df.drop_duplicates(subset=["url"], keep="first")
                .sort_values("published_at", kind="stable")
                .reset_index(drop=True))
        return df

    def _fmt(self, ts: pd.Timestamp) -> str:
        """Időpont az AV formátumában (YYYYMMDDTHHMM), az AV saját zónájában."""
        if ts.tzinfo is None:
            ts = ts.tz_localize(self.timezone)
        return ts.tz_convert(self.source_timezone).strftime("%Y%m%dT%H%M")


def _to_float(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")
