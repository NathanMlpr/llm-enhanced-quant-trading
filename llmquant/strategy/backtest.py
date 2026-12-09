"""Monthly-rebalanced long-only backtest engine.

Timeline (point-in-time discipline)
-----------------------------------
* Rebalance date ``t`` = first trading day of each month. Signals use the
  close of ``t``: prices ``<= t`` and text scores with ``available_date <= t``.
* The target weights are traded at the close of ``t`` and earn returns from
  ``t + 1`` onwards (no same-day look-ahead).
* Between two rebalances nothing is traded, so weights drift with prices:
  ``w_{i,d} = w_{i,d-1} (1 + r_{i,d}) / (1 + r_{p,d})``.
* Turnover at ``t`` = ``sum_i |w_target_i - w_drifted_i|`` (the initial
  purchase counts as turnover 1). Cost ``c = cost_bps / 1e4 * turnover`` is
  paid at the close of ``t``; it shows up in the next day's net return:
  ``1 + r_net = (1 - c) (1 + r_gross)``.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from llmquant.config import Config, load_config
from llmquant.strategy.portfolio import (
    Weighting,
    centile_rank,
    combine_scores,
    select_weights,
)
from llmquant.strategy.signals import momentum_signal, prepare_scores, text_signal

if TYPE_CHECKING:
    from llmquant.data.universe import Universe

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StrategySpec:
    """One strategy variant. ``None`` fields are filled from ``config.yaml``."""

    name: str
    llm_weight: float
    top_k: int | None = None
    weighting: Weighting | None = None
    max_weight: float | None = None
    lookback: int | None = None
    skip: int | None = None
    max_age_days: int | None = None
    cost_bps: float | None = None

    def resolved(self, cfg: Config) -> "StrategySpec":
        s = cfg.strategy
        defaults = {
            "top_k": s["top_k"], "weighting": s["weighting"], "max_weight": s["max_weight"],
            "lookback": s["momentum_lookback"], "skip": s["momentum_skip"],
            "max_age_days": s["text_max_age_days"], "cost_bps": s["cost_bps"],
        }
        return replace(self, **{k: v for k, v in defaults.items() if getattr(self, k) is None})


@dataclass
class BacktestResult:
    spec: StrategySpec
    returns: pd.Series  # daily net returns
    gross_returns: pd.Series  # daily returns before costs
    weights: pd.DataFrame  # rebalance date x ticker, target weights (0 = not held)
    turnover: pd.Series  # per rebalance date


@dataclass
class RunAllOutput:
    """Output of ``run_all``: daily net returns per name + full results for strategies."""

    returns: dict[str, pd.Series]
    results: dict[str, BacktestResult] = field(default_factory=dict)

    def returns_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.returns)


def resolve_backtest_end(cfg: Config, index: pd.DatetimeIndex | None = None) -> pd.Timestamp:
    """``dates.backtest_end`` as a Timestamp; ``null`` / ``"latest"`` = last available price date.

    The last date is taken from ``index`` when given, else from the price cache
    (``data/prices.parquet``), else today.
    """
    end = cfg.dates.get("backtest_end")
    if end is not None and str(end).strip().lower() not in ("", "latest", "none", "null"):
        return pd.Timestamp(end)
    if index is not None and len(index):
        return pd.Timestamp(index.max()).normalize()
    try:
        from llmquant.data.prices import trading_calendar

        cal = trading_calendar()
        if cal is not None and len(cal):
            return pd.Timestamp(cal.max()).normalize()
    except Exception as exc:  # price cache missing or unreadable
        logger.warning("cannot read the price calendar (%s); backtest_end = today", exc)
    return pd.Timestamp.today().normalize()


def rebalance_dates(index: pd.DatetimeIndex, start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DatetimeIndex:
    """First trading day of each month among ``index`` within [start, end]."""
    days = index[(index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))]
    first = pd.Series(days, index=days).groupby(days.to_period("M")).first()
    return pd.DatetimeIndex(first.values)


def target_portfolio(
    prices: pd.DataFrame, scores: pd.DataFrame | None, spec: StrategySpec, asof: pd.Timestamp,
    members: set[str] | None = None,
) -> pd.DataFrame:
    """Signals and target weights at the close of ``asof`` (one row per eligible ticker).

    Eligible = member of the index on ``asof`` (``members``; None = every column of
    ``prices``), has a price on ``asof`` and a valid momentum (enough history).
    Columns: momentum, text, momentum_rank, text_rank, composite, rank
    (1 = best composite), weight (0 if not selected). Reusable by ``main.py``.
    """
    asof = pd.Timestamp(asof)
    hist = prices.loc[prices.index <= asof]
    if hist.empty:
        return pd.DataFrame(columns=["momentum", "text", "momentum_rank", "text_rank", "composite", "rank", "weight"])
    has_price = hist.iloc[-1].notna()
    mom = momentum_signal(hist, asof, spec.lookback, spec.skip)
    mom = mom[has_price & mom.notna()]
    if members is not None:
        mom = mom[mom.index.isin(members)]
    txt = text_signal(scores, asof, spec.max_age_days).reindex(mom.index)
    composite = combine_scores(mom, txt, spec.llm_weight)
    mom_rank = centile_rank(mom)
    weights = select_weights(composite, spec.top_k, spec.weighting, spec.max_weight, tiebreak=mom_rank)
    out = pd.DataFrame({
        "momentum": mom,
        "text": txt,
        "momentum_rank": mom_rank,
        "text_rank": centile_rank(txt).fillna(0.5),
        "composite": composite,
    })
    out["weight"] = weights.reindex(out.index).fillna(0.0)
    # rang 1 = première action achetée, égalités départagées par le momentum
    order = out.assign(_t=mom_rank).sort_values(["weight", "composite", "_t"], ascending=False)
    out["rank"] = pd.Series(np.arange(1, len(out) + 1), index=order.index)
    return out.rename_axis("ticker")


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns; isolated missing prices are forward-filled (0 return)."""
    filled = prices.ffill()
    return filled / filled.shift(1) - 1.0


def run_backtest(
    prices: pd.DataFrame,
    scores: pd.DataFrame | None,
    spec: StrategySpec,
    cfg: Config | None = None,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    universe: "Universe | None | bool" = True,
) -> BacktestResult:
    """Simulate ``spec`` on ``prices`` (wide, adjusted closes) between ``start`` and ``end``.

    ``prices`` should include history before ``start`` (for momentum). The
    first return is on the day after the first rebalance date.
    ``universe``: index membership used at each rebalance (``True`` = the active
    universe of ``cfg``, ``None`` / ``False`` = every column of ``prices``).
    """
    cfg = cfg or load_config()
    universe = universe_of(cfg) if universe is True else (universe or None)
    spec = spec.resolved(cfg)
    start = pd.Timestamp(start or cfg.dates["backtest_start"])
    end = pd.Timestamp(end) if end is not None else resolve_backtest_end(cfg, prices.index)
    prices = prices.sort_index()
    scores = prepare_scores(scores)
    rets = daily_returns(prices).fillna(0.0)

    rebal = rebalance_dates(prices.index, start, end)
    if rebal.empty:
        raise ValueError(f"no trading day between {start.date()} and {end.date()}")
    days = prices.index[(prices.index >= rebal[0]) & (prices.index <= end)]
    rebal_set = set(rebal)
    tickers = prices.columns
    cost_rate = spec.cost_bps / 1e4

    w = np.zeros(len(tickers))  # current (drifted) weights after the close
    pending_cost = 0.0
    gross, net = [], []
    target_rows, turnover = {}, {}
    for i, day in enumerate(days):
        if i > 0:  # rendement du jour avec les poids de la veille, puis dérive des poids
            r = rets.loc[day].to_numpy()
            g = float(w @ r) if w.sum() > 0 else 0.0
            if w.sum() > 0:
                w = w * (1.0 + r) / (1.0 + g)
            gross.append(g)
            net.append((1.0 - pending_cost) * (1.0 + g) - 1.0)
            pending_cost = 0.0
        if day in rebal_set:
            members = universe.members(day) if universe is not None else None
            target = target_portfolio(prices, scores, spec, day, members)
            w_new = target["weight"].reindex(tickers).fillna(0.0).to_numpy()
            to = float(np.abs(w_new - w).sum())
            pending_cost = cost_rate * to  # frais payés à la clôture, visibles dans le rendement du lendemain
            w = w_new
            target_rows[day] = w_new
            turnover[day] = to

    idx = days[1:]
    weights = pd.DataFrame.from_dict(target_rows, orient="index", columns=tickers).rename_axis("date")
    logger.info("%s: %d rebalances, mean turnover %.2f", spec.name, len(turnover), np.mean(list(turnover.values())))
    return BacktestResult(
        spec=spec,
        returns=pd.Series(net, index=idx, name=spec.name),
        gross_returns=pd.Series(gross, index=idx, name=spec.name),
        weights=weights,
        turnover=pd.Series(turnover, name="turnover").rename_axis("date"),
    )


def universe_of(cfg: Config) -> "Universe | None":
    """Point-in-time universe of ``cfg``; None for a fixed list (every column is eligible)."""
    from llmquant.data.universe import load_universe

    try:
        u = load_universe(cfg)
    except (KeyError, FileNotFoundError) as exc:
        logger.warning("no universe membership (%s): every price column is eligible", exc)
        return None
    return None if u.is_fixed else u


def default_specs(cfg: Config) -> list[StrategySpec]:
    """The research variants: A momentum only, B LLM score only, C both."""
    return [
        StrategySpec("A - Momentum", 0.0),
        StrategySpec("B - LLM", 1.0),
        StrategySpec("C - Hybride LLM", float(cfg.strategy["llm_weight"])),
    ]


def run_all(
    prices: pd.DataFrame,
    benchmarks: pd.DataFrame,
    scores: pd.DataFrame | None,
    cfg: Config | None = None,
    specs: list[StrategySpec] | None = None,
) -> RunAllOutput:
    """Run every variant plus benchmarks over the full backtest period.

    * Strategies: ``default_specs(cfg)``; B and C are skipped with a warning when there
      are no LLM scores (A never needs scores).
    * "Univers équipondéré": all eligible universe stocks, equal weight,
      rebalanced monthly with the same costs (same engine, ``top_k = N``).
    * ETFs (``benchmarks`` columns): buy and hold, no costs.
    All series share the date index of "A - Momentum".
    """
    cfg = cfg or load_config()
    specs = specs or default_specs(cfg)
    out = RunAllOutput(returns={})
    for spec in specs:
        if spec.llm_weight > 0 and prepare_scores(scores).empty:
            logger.warning("skipping %r: no LLM scores available", spec.name)
            continue
        res = run_backtest(prices, scores if spec.llm_weight > 0 else None, spec, cfg)
        out.results[spec.name] = res
        out.returns[spec.name] = res.returns

    ew = StrategySpec("Univers équipondéré", 0.0, top_k=max(prices.shape[1], 1), weighting="equal", max_weight=1.0)
    res = run_backtest(prices, None, ew, cfg)
    out.results[ew.name] = res
    out.returns[ew.name] = res.returns

    index = next(iter(out.returns.values())).index
    bench_rets = daily_returns(benchmarks.sort_index())
    for ticker in benchmarks.columns:
        out.returns[ticker] = bench_rets[ticker].reindex(index).fillna(0.0).rename(ticker)
    return out


def sensitivity_grid(
    prices: pd.DataFrame,
    scores: pd.DataFrame | None,
    cfg: Config | None = None,
    llm_weights: list[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    top_ks: list[int] | None = None,
    period: tuple[str, str] | None = None,
    allow_oos: bool = False,
    **spec_kwargs: Any,
) -> pd.DataFrame:
    """Annualised Sharpe ratio for each (llm_weight, top_k), on the calibration period.

    Parameters must be chosen in-sample (2019-2022 by default: from
    ``backtest_start`` to the day before ``oos_start``) and only then
    evaluated out of sample. To prevent accidental data snooping, a period
    that reaches into the OOS window raises unless ``allow_oos=True``.
    Returns a DataFrame indexed by llm_weight, columns = top_k.
    """
    from llmquant.analysis.metrics import compute_metrics

    cfg = cfg or load_config()
    top_ks = list(top_ks or cfg.strategy.get("grid_top_k") or (5, 10, 15))
    oos_start = pd.Timestamp(cfg.dates["oos_start"])
    if period is None:
        period = (cfg.dates["backtest_start"], str((oos_start - pd.Timedelta(days=1)).date()))
    if pd.Timestamp(period[1]) >= oos_start and not allow_oos:
        raise ValueError("sensitivity_grid must be computed on the calibration period (before oos_start)")
    grid = pd.DataFrame(index=pd.Index(list(llm_weights), name="llm_weight"),
                        columns=pd.Index(list(top_ks), name="top_k"), dtype=float)
    for lw in llm_weights:
        for k in top_ks:
            spec = StrategySpec(f"grid w={lw} k={k}", float(lw), top_k=int(k), **spec_kwargs)
            res = run_backtest(prices, scores if lw > 0 else None, spec, cfg, start=period[0], end=period[1])
            grid.loc[lw, k] = compute_metrics(res.returns)["Sharpe"]
    return grid


def slugify(name: str) -> str:
    """'C - Hybride LLM' -> 'c_hybride_llm' (for file names)."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", ascii_name.lower()).strip("_")
