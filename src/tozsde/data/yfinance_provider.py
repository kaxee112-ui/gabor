"""Árfolyam-forrás: Yahoo Finance a `yfinance` csomagon keresztül.

Look-ahead védelem az időbélyegeknél (a `base.py` szerződése szerint):
    * A bar időbélyege a bar ZÁRÁSA. A yfinance napi barjai éjfélre (a nap
      elejére) vannak címkézve, ezért ezt a tőzsde zárási idejére (alapból
      16:00 New York) toljuk. Félnapos zárásnál (pl. 13:00) ez konzervatív:
      az adatot későbbre tesszük, nem korábbra.
    * Intraday barnál a yfinance a bar KEZDETÉT adja, ehhez hozzáadjuk az
      intervallum hosszát.
    * A még le nem zárult (folyamatban lévő) bart eldobjuk: annak "close"
      értéke csak egy pillanatnyi ár, a zárási időbélyeg pedig a jövőben van.

Megjegyzés az `adj_close`-ról: osztalékkal/splittel visszamenőleg korrigált ár,
vagyis a KÉSŐBBI vállalati eseményeket is tartalmazza. Hozamszámításra jó (az
arányok helyesek), de abszolút árszintként (pl. limit ár, stop szint) a `close`
oszlopot használd.
"""
from __future__ import annotations

import logging
from collections.abc import Callable

import pandas as pd

from .base import PRICE_COLUMNS, PriceProvider
from .cache import DataCache, is_closed_period

log = logging.getLogger(__name__)

HistoryFn = Callable[[str, str, str | None, str], pd.DataFrame]

_YF_COLUMNS = {
    "Open": "open", "High": "high", "Low": "low", "Close": "close",
    "Adj Close": "adj_close", "Volume": "volume",
}
_INTRADAY = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}


def _yf_history(ticker: str, start: str, end: str | None, interval: str) -> pd.DataFrame:
    """Valódi letöltés (élő hálózati hívás). Tesztekben ezt cseréljük le."""
    import yfinance as yf

    return yf.Ticker(ticker).history(start=start, end=end, interval=interval,
                                     auto_adjust=False, actions=False)


class YFinancePriceProvider(PriceProvider):
    """OHLCV a Yahoo Finance-ről, gyorsítótárral és bar-záró időbélyeggel."""

    def __init__(self, timezone: str = "America/New_York",
                 exchange_timezone: str = "America/New_York",
                 market_close: str = "16:00",
                 cache: DataCache | None = None,
                 cache_ttl: str | pd.Timedelta = "12h",
                 history_fn: HistoryFn | None = None):
        self.timezone = timezone
        self.exchange_timezone = exchange_timezone
        self.market_close = pd.Timedelta(f"{market_close}:00")
        self.cache = cache
        self.cache_ttl = pd.Timedelta(cache_ttl)
        self._history = history_fn or _yf_history

    # -- nyilvános API -------------------------------------------------------
    def get_prices(self, ticker: str, start: str, end: str | None = None,
                   interval: str = "1d") -> pd.DataFrame:
        """Árfolyamok [start, end] között (az `end` nap is benne van).

        Az index tz-aware, a bar zárási ideje `self.timezone` zónában.
        """
        if interval != "1d" and interval not in _INTRADAY:
            raise NotImplementedError(
                f"'{interval}' nem támogatott. Heti/havi barhoz töltsd le napin, "
                "és resample-öld (így a bar-zárás időpontja egyértelmű).")

        key = None
        if self.cache is not None:
            key = DataCache.make_key("prices_yf", ticker=ticker, start=start,
                                     end=end, interval=interval,
                                     tz=self.timezone, close=str(self.market_close))
            ttl = None if is_closed_period(end, self.exchange_timezone) else self.cache_ttl
            cached = self.cache.load(key, max_age=ttl)
            if cached is not None:
                log.debug("cache találat: %s %s", ticker, key)
                return cached

        # a yfinance `end` paramétere kizáró, ezért +1 nap
        yf_end = None if end is None else (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        raw = self._history(ticker, start, yf_end, interval)
        df = self.normalize(raw, interval)
        if df.empty:
            raise ValueError(f"Nincs árfolyamadat: {ticker} {start}..{end} ({interval}). "
                             "Hibás ticker vagy elérhetetlen Yahoo?")
        if key is not None:
            self.cache.save(key, df)
        return df

    # -- normalizálás (tesztelhető, hálózat nélkül) ------------------------
    def normalize(self, raw: pd.DataFrame, interval: str = "1d",
                  now: pd.Timestamp | None = None) -> pd.DataFrame:
        """Nyers yfinance DataFrame -> szerződés szerinti formátum."""
        if raw is None or raw.empty:
            return pd.DataFrame(columns=PRICE_COLUMNS,
                                index=pd.DatetimeIndex([], tz=self.timezone))
        df = raw.rename(columns=_YF_COLUMNS)
        if "adj_close" not in df.columns:
            log.warning("Nincs 'Adj Close' oszlop, az adj_close = close.")
            df["adj_close"] = df["close"]
        df = df[PRICE_COLUMNS].astype(float)

        idx = pd.DatetimeIndex(df.index)
        if idx.tz is None:
            idx = idx.tz_localize(self.exchange_timezone)
        else:
            idx = idx.tz_convert(self.exchange_timezone)

        if interval == "1d":
            # napi bar: a nap (tőzsdei zónában) + zárási idő
            idx = idx.normalize().tz_localize(None) + self.market_close
            idx = idx.tz_localize(self.exchange_timezone)
        else:
            idx = idx + pd.Timedelta(interval.replace("m", "min"))

        df.index = idx.tz_convert(self.timezone)
        df.index.name = "timestamp"
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df = df.dropna(subset=["open", "high", "low", "close"])

        # le nem zárult bar eldobása (a záró időbélyeg még a jövőben van)
        now = now if now is not None else pd.Timestamp.now(tz=self.timezone)
        return df[df.index <= now]
