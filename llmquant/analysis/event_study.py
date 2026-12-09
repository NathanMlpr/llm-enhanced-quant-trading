"""Event study: do stocks drift after good / bad press releases?

For each filing ``i`` (ticker, available_date, score):

* day 0 = ``available_date`` (first trading day the information is usable,
  at the close); if it is not in the price index, the next trading day;
* abnormal return on day ``k`` = ``r_stock - r_SPY`` (market-adjusted model:
  beta = 1, no estimation window, simple and transparent for large caps);
* ``CAR_i(h) = sum_{k=1..h} AR_{i,k}`` for ``h = 1..horizon`` (``CAR(0) = 0``).
  Day 0 itself is excluded: the reaction on the release day is not tradable
  by a strategy that uses closing prices.

Filings are grouped into score quintiles computed on the pooled sample
(all filings, all dates). This uses the full-sample distribution of scores,
which is fine for a descriptive study but would be look-ahead in a strategy
(the backtest uses cross-sectional ranks at each date instead).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from llmquant.strategy.signals import prepare_scores

logger = logging.getLogger(__name__)


def event_cars(
    prices: pd.DataFrame,
    market: pd.Series,
    scores: pd.DataFrame,
    horizon: int = 60,
    score_col: str = "overall",
    require_full: bool = True,
) -> pd.DataFrame:
    """Per-event CAR paths. Rows = filings; columns: ticker, accession,
    available_date, score, then ``0..horizon`` (CAR after k trading days).

    ``require_full=True`` drops events without ``horizon`` days of future
    prices so every quintile path is built on a constant set of events.
    """
    ev = prepare_scores(scores, score_col)
    stock_ret = prices.sort_index().ffill().pct_change(fill_method=None)
    mkt_ret = market.sort_index().ffill().pct_change(fill_method=None).reindex(stock_ret.index)
    abnormal = stock_ret.sub(mkt_ret, axis=0)
    idx = abnormal.index
    rows = []
    for e in ev.itertuples(index=False):
        if e.ticker not in abnormal.columns:
            continue
        pos0 = idx.searchsorted(e.available_date, side="left")
        if pos0 >= len(idx):
            continue
        ar = abnormal[e.ticker].iloc[pos0 + 1: pos0 + 1 + horizon].to_numpy()  # de j+1 à j+horizon
        if require_full and (len(ar) < horizon or np.isnan(ar).any()):
            continue
        path = np.full(horizon + 1, np.nan)
        path[0] = 0.0
        path[1: len(ar) + 1] = np.cumsum(ar)
        rows.append([e.ticker, getattr(e, "accession", None), e.available_date, getattr(e, score_col), *path])
    cols = ["ticker", "accession", "available_date", "score", *range(horizon + 1)]
    return pd.DataFrame(rows, columns=cols)


def score_quantile(score: pd.Series, n_quantiles: int = 5) -> pd.Series:
    """Quantile bucket 1 (lowest scores) .. n (highest) on the pooled sample.

    ``bucket = ceil(pct_rank * n)`` with average ranks, so equal scores always
    fall in the same bucket (LLM scores are coarse); buckets can then be
    slightly unequal in size.
    """
    pct = score.rank(method="average", pct=True)
    return np.ceil(pct * n_quantiles).clip(1, n_quantiles).astype(int)


def car_by_quantile(cars: pd.DataFrame, n_quantiles: int = 5) -> pd.DataFrame:
    """Tidy mean CAR path per quantile: columns quantile, day, mean_car, sem, n."""
    day_cols = [c for c in cars.columns if isinstance(c, (int, np.integer))]
    if cars.empty:
        return pd.DataFrame(columns=["quantile", "day", "mean_car", "sem", "n"])
    cars = cars.assign(quantile=score_quantile(cars["score"], n_quantiles))
    long = cars.melt(id_vars=["quantile"], value_vars=day_cols, var_name="day", value_name="car").dropna()
    out = long.groupby(["quantile", "day"])["car"].agg(mean_car="mean", sem="sem", n="count").reset_index()
    out["day"] = out["day"].astype(int)
    return out


def event_study(
    prices: pd.DataFrame,
    market: pd.Series,
    scores: pd.DataFrame,
    horizon: int = 60,
    n_quantiles: int = 5,
    score_col: str = "overall",
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Mean CAR (vs ``market``, e.g. SPY) from day +1 to +``horizon`` per score quintile.

    Optionally restricts events to ``start <= available_date <= end``.
    Returns the tidy table of ``car_by_quantile`` (ready for a line plot).
    """
    ev = prepare_scores(scores, score_col)
    if start is not None:
        ev = ev[ev["available_date"] >= pd.Timestamp(start)]
    if end is not None:
        ev = ev[ev["available_date"] <= pd.Timestamp(end)]
    cars = event_cars(prices, market, ev, horizon, score_col)
    logger.info("event study: %d events with a full %d-day window", len(cars), horizon)
    return car_by_quantile(cars, n_quantiles)
