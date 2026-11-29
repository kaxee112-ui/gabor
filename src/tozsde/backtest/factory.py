"""Backtest-összetevők létrehozása a config/settings.yaml alapján."""
from __future__ import annotations

from typing import Any

from ..portfolio import PortfolioRules
from ..risk import RiskLimits, StopRule
from .costs import CostModel
from .strategies import SentimentBrake, SentimentStrategy

EXECUTIONS = ("next_open",)


def costs_from_config(cfg: dict[str, Any]) -> CostModel:
    b = cfg.get("backtest", {})
    if b.get("execution", "next_open") not in EXECUTIONS:
        raise ValueError(f"Nem támogatott végrehajtás: {b.get('execution')!r}. "
                         "Csak 'next_open' (t napi jel -> t+1 nyitó) van, look-ahead ellen.")
    return CostModel(commission_bps=float(b.get("commission_bps", 5)),
                     spread_bps=float(b.get("spread_bps", 5)),
                     slippage_bps=float(b.get("slippage_bps", 5)))


def limits_from_config(cfg: dict[str, Any]) -> RiskLimits:
    r = cfg.get("risk", {})
    return RiskLimits(max_position_weight=float(r.get("max_position_weight", 0.25)),
                      max_gross_exposure=float(r.get("max_gross_exposure", 1.0)),
                      max_drawdown_stop=r.get("max_drawdown_stop", 0.20),
                      cooldown_bars=int(r.get("cooldown_bars", 20)))


def stop_rule_from_config(cfg: dict[str, Any]) -> StopRule | None:
    r = cfg.get("risk", {})
    sl, tp = r.get("stop_loss_pct", 0.05), r.get("take_profit_pct")
    if sl is None and tp is None:
        return None
    return StopRule(stop_loss_pct=sl, take_profit_pct=tp, trailing=bool(r.get("trailing_stop", False)),
                    reentry_bars=r.get("stop_reentry_bars", 5))


def portfolio_from_config(cfg: dict[str, Any]) -> PortfolioRules:
    p = cfg.get("portfolio", {})
    return PortfolioRules(weighting=p.get("weighting", "inverse_vol"),
                          vol_lookback=int(p.get("vol_lookback", 63)),
                          target_vol=p.get("target_vol", 0.15),
                          target_vol_lookback=int(p.get("target_vol_lookback", 21)),
                          rebalance=p.get("rebalance", "weekly"))


def strategy_from_config(cfg: dict[str, Any], **overrides: Any) -> SentimentStrategy:
    """A config `strategy` része; az `overrides` felülírja (walk-forward paraméterrács)."""
    s = {**cfg.get("strategy", {}), **overrides}
    name = s.pop("name", "sentiment")
    if name != "sentiment":
        raise ValueError(f"Ismeretlen stratégia: {name!r} (jelenleg: 'sentiment').")
    return SentimentStrategy(**s)


BRAKE_KEYS = ("lookback", "min_periods", "brake_z", "release_z", "scale")


def brake_from_config(cfg: dict[str, Any], label: str = "", **overrides: Any) -> SentimentBrake:
    """A config `brake` része (+ a `strategy` megbízhatósági szabályai); az `overrides`
    felülírja (walk-forward rács)."""
    b, s = cfg.get("brake", {}), cfg.get("strategy", {})
    kw = {k: b[k] for k in BRAKE_KEYS if k in b}
    kw.update(min_news_count=s.get("min_news_count", 0), min_news_ratio=s.get("min_news_ratio", 0.0))
    kw.update(overrides)
    return SentimentBrake(label=label, **kw)


def backtest_kwargs_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """A run_backtest() kulcsszavas argumentumai a configból (a stratégián kívül)."""
    b, m = cfg.get("backtest", {}), cfg.get("metrics", {})
    return dict(costs=costs_from_config(cfg), limits=limits_from_config(cfg),
                stop_rule=stop_rule_from_config(cfg), portfolio=portfolio_from_config(cfg),
                initial_capital=float(b.get("initial_capital", 10_000.0)),
                adjust_dividends=bool(b.get("adjust_dividends", True)),
                periods_per_year=int(m.get("periods_per_year", 252)),
                risk_free_rate=float(m.get("risk_free_rate", 0.0)))
