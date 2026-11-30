"""Hírforrás: Finnhub company-news végpont (ingyenes kulccsal is elérhető).

Dokumentáció: https://finnhub.io/docs/api/company-news
Kulcs: FINNHUB_API_KEY a .env-ben (ingyenes regisztráció: https://finnhub.io/register).

Look-ahead védelem:
    * A `datetime` mező Unix időbélyeg (másodperc, UTC). Ez egyértelmű, nincs
      időzóna-találgatás: `published_at` = ez az időpont, a config zónájára váltva.
    * A letöltés ideje sehol nem keveredik bele.

Korlátok az ingyenes csomagban (2026-11 állapot, változhat):
    * kb. 1 év visszamenőleges hír, 60 lekérés/perc;
    * egy lekérés találatszáma korlátos (élesben ~250, a legfrissebbek), ezért
      az időszakot `chunk_days` napos ablakokra bontjuk (alapból 7 nap), és ha
      egy ablak eléri a `split_threshold` darabot, kettévágjuk és újrakérjük.
      Így egy ablak eleje sem marad ki csendben.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd

from ..config import get_secret
from .base import (NEWS_COLUMNS, AccessDeniedError, DataSourceError,
                   RateLimitError)
from .cache import DataCache, is_closed_period

log = logging.getLogger(__name__)

API_URL = "https://finnhub.io/api/v1/company-news"
API_KEY_ENV = "FINNHUB_API_KEY"
EXTRA_COLUMNS = ["fh_id", "fh_category", "fh_related"]
FREE_HISTORY = pd.Timedelta(days=365)



RATE_LIMIT_WAITS = (61, 61, 120, None)   # mp; None = utolsó próba


def finnhub_symbol(ticker: str) -> str:
    """Yahoo-jelölés -> Finnhub-jelölés: a részvényosztályt a Yahoo kötőjellel
    (BRK-B), a Finnhub ponttal (BRK.B) írja."""
    return ticker.upper().replace("-", ".")

class FinnhubError(DataSourceError):
    """A Finnhub hibát adott vissza."""


class FinnhubRateLimitError(FinnhubError, RateLimitError):
    """HTTP 429: túl sok lekérés."""


class FinnhubAccessError(FinnhubError, AccessDeniedError):
    """HTTP 401/403: hiányzó, hibás vagy nem jogosult kulcs."""


class FinnhubNewsProvider:
    """Ticker-specifikus hírek pontos (UTC) publikálási idővel."""

    def __init__(self, api_key: str | None = None,
                 timezone: str = "America/New_York",
                 cache: DataCache | None = None,
                 cache_ttl: str | pd.Timedelta = "24h",
                 chunk_days: int = 7,
                 split_threshold: int = 200,
                 request_pause: float = 1.1,
                 session: Any | None = None,
                 timeout: float = 30.0):
        self._api_key = api_key
        self.timezone = timezone
        self.cache = cache
        self.cache_ttl = pd.Timedelta(cache_ttl)
        self.chunk_days = int(chunk_days)
        self.split_threshold = int(split_threshold)
        self.request_pause = float(request_pause)
        self.timeout = timeout
        self._session = session
        self.requests_made = 0

    # -- nyilvános API -------------------------------------------------------
    def get_news(self, ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
        """Hírek [start, end] napok között, `published_at` szerint növekvő sorrendben."""
        key = None
        if self.cache is not None:
            key = DataCache.make_key("news_fh", ticker=ticker, start=start, end=end,
                                     tz=self.timezone, chunk=self.chunk_days,
                                     split=self.split_threshold)
            ttl = None if is_closed_period(end, self.timezone) else self.cache_ttl
            cached = self.cache.load(key, max_age=ttl)
            if cached is not None:
                log.debug("cache találat: %s %s", ticker, key)
                return cached

        df = self._download(ticker, start, end)
        if key is not None:
            self.cache.save(key, df)
        return df

    # -- letöltés ----------------------------------------------------------
    def _download(self, ticker: str, start: str, end: str | None) -> pd.DataFrame:
        api_key = self._api_key or get_secret(API_KEY_ENV)
        if not api_key:
            raise FinnhubAccessError(
                f"Hiányzik a {API_KEY_ENV}. Regisztrálj ingyen a finnhub.io-n, "
                "és írd a kulcsot a .env fájlba.")

        today = pd.Timestamp.now(tz=self.timezone).normalize().tz_localize(None)
        d0 = pd.Timestamp(start).tz_localize(None).normalize()
        d1 = today if end is None else pd.Timestamp(end).tz_localize(None).normalize()
        if d0 < today - FREE_HISTORY:
            log.warning("%s: a Finnhub ingyenes csomag kb. 1 évre ad hírt; "
                        "%s előtti időszakra valószínűleg üres lesz.", ticker,
                        (today - FREE_HISTORY).date())

        items: list[dict[str, Any]] = []
        first = True
        # Csonkolás elleni védelem: a Finnhub egy lekérésre csak korlátos számú
        # (legfrissebb) hírt ad. Ha egy ablak elérte a küszöböt, kettévágjuk és
        # újrakérjük, különben az ablak eleje csendben hiányozna az adatból.
        pending = list(self.windows(d0, d1, self.chunk_days))[::-1]
        while pending:
            w0, w1 = pending.pop()
            if not first:
                time.sleep(self.request_pause)
            first = False
            got = self._request({"symbol": finnhub_symbol(ticker),
                                 "from": w0.strftime("%Y-%m-%d"),
                                 "to": w1.strftime("%Y-%m-%d"),
                                 "token": api_key})
            if len(got) >= self.split_threshold and w1 > w0:
                mid = w0 + (w1 - w0) // 2
                mid = mid.normalize()
                log.debug("%s %s..%s: %d hír, ablak felezése", ticker, w0.date(), w1.date(), len(got))
                pending.append((mid + pd.Timedelta(days=1), w1))
                pending.append((w0, mid))
                continue
            if len(got) >= self.split_threshold:
                log.warning("%s %s: egy napra is %d hír jött, lehet csonkolt.",
                            ticker, w0.date(), len(got))
            items.extend(got)
        df = self.parse(items, ticker)
        # a szerződés szerinti [start, end] napokra szűrünk (config zónában)
        lo = d0.tz_localize(self.timezone)
        hi = (d1 + pd.Timedelta(days=1)).tz_localize(self.timezone)
        return df[(df["published_at"] >= lo) & (df["published_at"] < hi)].reset_index(drop=True)

    @staticmethod
    def windows(d0: pd.Timestamp, d1: pd.Timestamp, days: int):
        """[d0, d1] felbontása legfeljebb `days` napos, átfedés nélküli ablakokra."""
        cur = d0
        while cur <= d1:
            stop = min(cur + pd.Timedelta(days=days - 1), d1)
            yield cur, stop
            cur = stop + pd.Timedelta(days=1)

    def _request(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        if self._session is None:
            import requests
            self._session = requests.Session()
        for wait in RATE_LIMIT_WAITS:   # 429 után vár (a percenkénti keret újraindul), és újrapróbál
            resp = self._session.get(API_URL, params=params, timeout=self.timeout)
            self.requests_made += 1
            status = getattr(resp, "status_code", 200)
            if status != 429 or wait is None:
                break
            log.warning("Finnhub: túl sok lekérés (429), %d mp várakozás, utána újra.", wait)
            time.sleep(wait)
        if status == 429:
            raise FinnhubRateLimitError("Finnhub: túl sok lekérés (429). Várj egy percet.")
        if status in (401, 403):
            raise FinnhubAccessError(f"Finnhub: a kulcs nem jogosult ({status}). "
                                     "Ellenőrizd a FINNHUB_API_KEY értékét.")
        resp.raise_for_status()
        return self.check_payload(resp.json())

    # -- válasz-feldolgozás (tesztelhető, hálózat nélkül) ------------------
    @staticmethod
    def check_payload(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) and "error" in payload:
            msg = str(payload["error"])
            if "limit" in msg.lower():
                raise FinnhubRateLimitError(f"Finnhub kvóta: {msg}")
            if "access" in msg.lower() or "token" in msg.lower() or "key" in msg.lower():
                raise FinnhubAccessError(f"Finnhub: {msg}")
            raise FinnhubError(f"Finnhub hiba: {msg}")
        raise FinnhubError(f"Váratlan Finnhub válasz: {type(payload).__name__}")

    def parse(self, items: list[dict[str, Any]], ticker: str) -> pd.DataFrame:
        cols = NEWS_COLUMNS + EXTRA_COLUMNS
        rows = [{
            "published_at": it.get("datetime"),
            "ticker": ticker.upper(),
            "headline": it.get("headline", "") or "",
            "summary": it.get("summary", "") or "",
            "source": it.get("source", "") or "",
            "url": it.get("url", "") or "",
            "fh_id": it.get("id"),
            "fh_category": it.get("category", ""),
            "fh_related": it.get("related", ""),
        } for it in items]
        df = pd.DataFrame(rows, columns=cols)
        secs = pd.to_numeric(df["published_at"], errors="coerce")
        bad = secs.isna() | (secs <= 0)
        if bad.any():
            log.warning("%d hír hiányzó / hibás időbélyeggel kihagyva.", int(bad.sum()))
        df = df[~bad].copy()
        df["published_at"] = (pd.to_datetime(secs[~bad].astype("int64"), unit="s", utc=True)
                              .dt.tz_convert(self.timezone))
        if df.empty:
            df["published_at"] = pd.Series(pd.DatetimeIndex([], tz=self.timezone))
            return df.reset_index(drop=True)
        dedup_key = df["url"].where(df["url"] != "", df["fh_id"].astype(str))
        df = (df[~dedup_key.duplicated(keep="first")]
                .sort_values("published_at", kind="stable")
                .reset_index(drop=True))
        return df
