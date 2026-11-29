"""Backtest motor: szignál -> célsúly -> végrehajtás költségekkel -> eredmény.

Időzítési szabály (look-ahead ellen):
    A t bar adataiból (a t napi 15:30-as hangulat, a t napi záróár) született
    szignál legkorábban t+1 NYITÓN kerül végrehajtásra. A motor a t sorban
    számolt célsúlyt mindig a következő bar nyitóján teljesíti. A stratégiának
    ezt NEM kell magának eltolnia, és nem is szabad (dupla eltolás).

Feldolgozási sorrend naponként (i. nap):
    1. nyitó: az i-1. nap végén kiszámolt célsúlyok teljesítése a nyitó áron,
       CostModel költséggel (jutalék + fél spread + slippage, mindkét oldalon).
       Irányváltás (belépés / kilépés / fordulás) mindig azonnal megy; a méret
       igazítása csak rebalance napon (portfolio.rebalance), a költség miatt.
    2. napközben: stop-loss / take-profit (risk.check_stop_exit) konzervatívan:
       gapnél a nyitó áron, ha a stop és a take-profit is teljesülhetett, a stop
       győz. Stop után az eszköz `StopRule.reentry_bars` barig nem lép vissza
       ugyanabba az irányba (különben másnap rögtön visszavásárolna), kivéve,
       ha közben a szignál vált.
    3. zárás: értékelés záróáron, napi nettó és bruttó hozam.
    4. drawdown-vészfék (risk.RiskLimits.max_drawdown_stop): ha a tőke a
       csúcstól ennyit esett, a következő nyitón minden pozíció zár, és
       `cooldown_bars` napig nincs új pozíció. Utána az új csúcs a mostani tőke.
    5. a következő napi célsúly a mai sorból (portfolio.target_weights).

Egyszerűsítések (szándékosan konzervatív vagy semleges irányban):
    * törtrészvény megengedett (kis tőkénél is pontos súlyok);
    * a short pozíció nem kap kamatot és nem fizet kölcsöndíjat;
    * a pénz nem kamatozik (kockázatmentes hozam = 0, configból állítható a mutatókhoz);
    * osztalék: alapból az OHLC az adj_close/close aránnyal korrigált (teljes hozam).
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..metrics import summary
from ..portfolio import PortfolioRules, rebalance_days, target_weights
from ..risk import RiskLimits, StopRule, check_stop_exit
from .costs import CostModel

log = logging.getLogger(__name__)

OHLC = ["open", "high", "low", "close"]


class Strategy(ABC):
    """Szabályalapú stratégia. Egyszerű, kevés paraméter (Occam borotvája)."""

    @property
    def name(self) -> str:
        return type(self).__name__

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Célirány barokként: -1 (short), 0 (nincs), +1 (long). Köztes érték
        (pl. 0.5) a teljes méret ennyiszerese (részleges pozíció, pl. vészfék).

        A t sor értéke csak a t sorig ismert adatot használhatja (rolling,
        soha nem center=True, nem shift(-1)). A végrehajtás t+1 nyitón történik.
        """


@dataclass
class BacktestResult:
    returns: pd.Series                # napi nettó, költségek utáni hozam
    gross_returns: pd.Series          # költség előtti hozam (összehasonlításhoz)
    positions: pd.DataFrame           # záráskori súly eszközönként (a tőke arányában)
    costs: pd.Series                  # napi költség a nap eleji tőke arányában
    equity: pd.Series | None = None   # tőke záráskor (pénzben)
    trades: pd.DataFrame | None = None  # belépés, kilépés, ok (signal/stop/take_profit/drawdown/open)
    signals: pd.DataFrame | None = None  # a stratégia nyers iránya (t sor -> t+1 nyitó)
    drawdown_events: list = field(default_factory=list)  # a vészfék kioldásainak napjai
    metrics: dict = field(default_factory=dict)


TRADE_COLUMNS = ["ticker", "side", "entry_time", "entry_price", "exit_time",
                 "exit_price", "exit_reason", "bars", "return_net"]


def _prepare(data: pd.DataFrame | dict[str, pd.DataFrame], adjust_dividends: bool
             ) -> tuple[dict[str, pd.DataFrame], pd.DatetimeIndex]:
    if isinstance(data, pd.DataFrame):
        data = {str(data.attrs.get("ticker", "ASSET")): data}
    if not data:
        raise ValueError("Nincs adat a backtesthez.")
    out: dict[str, pd.DataFrame] = {}
    for t, df in data.items():
        missing = [c for c in OHLC if c not in df.columns]
        if missing:
            raise KeyError(f"{t}: hiányzó oszlop(ok): {missing}")
        idx = pd.DatetimeIndex(df.index)
        if idx.tz is None:
            raise ValueError(f"{t}: időzóna nélküli index; csak tz-aware időt fogadunk el.")
        if not idx.is_monotonic_increasing or idx.has_duplicates:
            raise ValueError(f"{t}: az index nem szigorúan növekvő.")
        df = df.copy()
        if adjust_dividends and "adj_close" in df.columns:
            f = (df["adj_close"] / df["close"]).where(lambda s: s > 0).ffill().fillna(1.0)
            df[OHLC] = df[OHLC].mul(f, axis=0)
        out[t] = df
    common = None
    for df in out.values():
        common = df.index if common is None else common.intersection(df.index)
    for t, df in out.items():
        dropped = len(df) - len(common)
        if dropped:
            log.warning("%s: %d bar kimarad (nem minden eszköznek van aznap adata).", t, dropped)
        out[t] = df.loc[common]
    if out[next(iter(out))][OHLC].isna().any().any():
        raise ValueError("Hiányzó OHLC érték az adatban.")
    return out, common


def _signals(data: dict[str, pd.DataFrame], strategy: Strategy) -> pd.DataFrame:
    cols = {}
    for t, df in data.items():
        s = strategy.generate_signals(df)
        if not isinstance(s, pd.Series) or not s.index.equals(df.index):
            raise ValueError(f"{strategy.name}: a szignál indexe nem egyezik az adatéval ({t}).")
        cols[t] = s.astype(float).clip(-1.0, 1.0).fillna(0.0)
    return pd.DataFrame(cols, index=next(iter(data.values())).index)


def run_backtest(data: pd.DataFrame | dict[str, pd.DataFrame], strategy: Strategy,
                 costs: CostModel = CostModel(),
                 limits: RiskLimits = RiskLimits(),
                 stop_rule: StopRule | None = StopRule(),
                 portfolio: PortfolioRules = PortfolioRules(),
                 initial_capital: float = 10_000.0,
                 trade_start: str | pd.Timestamp | None = None,
                 adjust_dividends: bool = True,
                 periods_per_year: int = 252,
                 risk_free_rate: float = 0.0) -> BacktestResult:
    """Futtatja a stratégiát egy vagy több eszközön (dict: ticker -> OHLC DataFrame).

    trade_start: ettől a naptól (a sorától) születhet célsúly; a korábbi adat
        csak bemelegítés (vol-becslés, gördülő ablakok). Az eredmény és a mutatók
        ettől a naptól számítanak, így két stratégia azonos időszakon hasonlítható.
    """
    data, index = _prepare(data, adjust_dividends)
    tickers = list(data)
    sig = _signals(data, strategy)
    closes = pd.DataFrame({t: data[t]["close"] for t in tickers}, index=index)
    tw = target_weights(sig, closes, portfolio, limits, periods_per_year)

    start_pos = 0
    if trade_start is not None:
        ts = pd.Timestamp(trade_start)
        ts = ts.tz_localize(index.tz) if ts.tzinfo is None else ts
        start_pos = int(index.searchsorted(ts))
        if start_pos >= len(index):
            raise ValueError(f"A trade_start ({trade_start}) az adat vége utánra esik.")
        tw.iloc[:start_pos] = 0.0

    O, H, L, C = (np.column_stack([data[t][c].to_numpy(float) for t in tickers]) for c in OHLC)
    TW = tw.to_numpy(float)
    LVL = sig.abs().to_numpy(float)  # jelszint (pl. 1 -> 0.5 vészféknél): változáskor azonnal igazít
    rb = rebalance_days(index, portfolio.rebalance).to_numpy()
    rate = costs.per_side_rate
    n, k = C.shape

    cash = float(initial_capital)
    shares = np.zeros(k)
    side = np.zeros(k, dtype=int)
    entry = np.full(k, np.nan)
    ref = np.full(k, np.nan)
    blocked = np.zeros(k, dtype=int)
    blocked_until = np.zeros(k, dtype=int)
    open_tr: list[dict | None] = [None] * k
    trades: list[dict] = []
    pending = np.zeros(k)
    pending_reason = "signal"
    peak, pause, dd_events = cash, 0, []
    max_dd = limits.max_drawdown_stop

    equity = np.zeros(n)
    day_costs = np.zeros(n)
    weights = np.zeros((n, k))

    def close_trade(a: int, i: int, px: float, reason: str) -> None:
        tr = open_tr[a]
        if tr is None:
            return
        tr.update(exit_time=index[i], exit_price=px, exit_reason=reason, bars=i - tr.pop("_i"))
        tr["return_net"] = tr["side"] * (px / tr["entry_price"] - 1) - 2 * rate
        trades.append(tr)
        open_tr[a] = None

    for i in range(n):
        cost_today = 0.0
        # 1. nyitó: tegnapi célsúlyok teljesítése
        if i > 0:
            eq_open = cash + float(shares @ O[i])
            for a in range(k):
                tgt = pending[a]
                new_side = int(np.sign(tgt))
                level_changed = i >= 2 and LVL[i - 1, a] != LVL[i - 2, a]
                if new_side != side[a] or (new_side != 0 and (rb[i] or level_changed)):
                    desired = tgt * eq_open / O[i, a]
                    delta = desired - shares[a]
                    if delta != 0.0:
                        c = abs(delta) * O[i, a] * rate
                        cash -= delta * O[i, a] + c
                        cost_today += c
                        shares[a] = desired
                    if new_side != side[a]:
                        if side[a] != 0:
                            close_trade(a, i, O[i, a], pending_reason)
                        if new_side != 0:
                            open_tr[a] = {"ticker": tickers[a], "side": new_side,
                                          "entry_time": index[i], "entry_price": O[i, a], "_i": i}
                            entry[a] = ref[a] = O[i, a]
                        side[a] = new_side
        # 2. napközben: stop-loss / take-profit
        if stop_rule is not None:
            for a in range(k):
                if side[a] == 0:
                    continue
                r = (ref[a] if stop_rule.trailing else entry[a])
                hit = check_stop_exit(int(side[a]), r, O[i, a], H[i, a], L[i, a], stop_rule)
                if hit is None:
                    continue
                reason, px = hit
                value = shares[a] * px
                c = abs(value) * rate
                cash += value - c
                cost_today += c
                close_trade(a, i, px, reason)
                blocked[a] = side[a]
                rb_n = stop_rule.reentry_bars
                blocked_until[a] = n + 1 if rb_n is None else i + rb_n
                shares[a] = 0.0
                side[a] = 0
        # 3. zárás: értékelés
        eq = cash + float(shares @ C[i])
        equity[i] = eq
        day_costs[i] = cost_today
        weights[i] = shares * C[i] / eq if eq > 0 else 0.0
        for a in range(k):  # trailing referencia: csak a mai zárásig ismert szélsőérték
            if side[a] > 0:
                ref[a] = max(ref[a], C[i, a])
            elif side[a] < 0:
                ref[a] = min(ref[a], C[i, a])
        # 4. drawdown-vészfék
        if max_dd is not None:
            if pause > 0:
                pause -= 1
                if pause == 0:
                    peak = eq
            else:
                peak = max(peak, eq)
                if eq / peak - 1 <= -max_dd and limits.cooldown_bars > 0:
                    pause = limits.cooldown_bars
                    dd_events.append(index[i])
        # 5. holnapi célsúly a mai sorból
        nxt = TW[i].copy()
        for a in range(k):
            s = int(np.sign(nxt[a]))
            if blocked[a] != 0:
                if s == blocked[a] and i < blocked_until[a]:
                    nxt[a] = 0.0
                else:
                    blocked[a] = 0
        pending_reason = "signal"
        if pause > 0:
            nxt[:] = 0.0
            pending_reason = "drawdown"
        pending = nxt

    for a in range(k):  # a végén nyitva maradt pozíciók: utolsó záróáron, "open" jelöléssel
        if open_tr[a] is not None:
            close_trade(a, n - 1, C[n - 1, a], "open")

    eq_s = pd.Series(equity, index=index, name="equity")
    prev = eq_s.shift(1).fillna(initial_capital)
    net = (eq_s / prev - 1).rename("net")
    cost_frac = pd.Series(day_costs / prev.to_numpy(), index=index, name="costs")
    gross = (net + cost_frac).rename("gross")
    pos = pd.DataFrame(weights, index=index, columns=tickers)
    tr_df = pd.DataFrame(trades, columns=TRADE_COLUMNS)

    sl = slice(start_pos, None)
    res = BacktestResult(returns=net.iloc[sl], gross_returns=gross.iloc[sl],
                         positions=pos.iloc[sl], costs=cost_frac.iloc[sl],
                         equity=eq_s.iloc[sl], trades=tr_df, signals=sig.iloc[sl],
                         drawdown_events=dd_events)
    res.metrics = backtest_metrics(res, initial_capital, periods_per_year, risk_free_rate)
    return res


def backtest_metrics(res: BacktestResult, initial_capital: float,
                     periods_per_year: int = 252, risk_free_rate: float = 0.0) -> dict:
    """A kötelező mutatók (Sharpe, Sortino, Max Drawdown, Profit Factor) + kereskedési adatok."""
    m = summary(res.returns, risk_free_rate, periods_per_year)
    m["gross_total_return"] = float((1 + res.gross_returns.fillna(0)).prod() - 1)
    years = max(len(res.returns) / periods_per_year, 1e-9)
    m["cost_drag_annual"] = float(res.costs.sum() / years)
    gross_w = res.positions.abs().sum(axis=1)
    m["exposure"] = float(gross_w.mean()) if len(gross_w) else float("nan")
    t = res.trades if res.trades is not None else pd.DataFrame(columns=TRADE_COLUMNS)
    # a végén nyitva maradt kötés is számít (utolsó záróáron értékelve): nélküle egy
    # hosszan tartott nyerő pozíció kimaradna, és csak a stoppal zárt vesztesek maradnának
    m["n_trades"] = int(len(t))
    m["open_trades"] = int((t["exit_reason"] == "open").sum())
    m["win_rate"] = float((t["return_net"] > 0).mean()) if len(t) else float("nan")
    m["avg_trade_return"] = float(t["return_net"].mean()) if len(t) else float("nan")
    m["stop_exits"] = int(t["exit_reason"].isin(["stop", "take_profit"]).sum())
    m["drawdown_stops"] = len(res.drawdown_events)
    m["final_equity"] = float(res.equity.iloc[-1]) if res.equity is not None and len(res.equity) \
        else float(initial_capital)
    m["n_days"] = int(len(res.returns))
    return m
