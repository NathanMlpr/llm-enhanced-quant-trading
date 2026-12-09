"""Point-in-time signals: price momentum and text (press-release) scores.

Every function takes an ``asof`` date and only looks at information that was
public at the close of that day:

* prices with index ``<= asof``;
* text scores with ``available_date <= asof`` (``available_date`` is the first
  trading day on which the filing can be traded on, see ``data/edgar.py``).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

def momentum_signal(
    prices: pd.DataFrame, asof: pd.Timestamp, lookback: int = 63, skip: int = 0
) -> pd.Series:
    """Past total return of each ticker, measured at the close of ``asof``.

    ``momentum = P[t - skip] / P[t - skip - lookback] - 1`` where ``t`` is the
    last trading day ``<= asof`` and offsets are counted in trading days.
    ``skip`` > 0 ignores the most recent days (classic "12-1" momentum skips
    the last month to avoid short-term reversal).

    A ticker gets NaN (and is therefore not eligible) when one of the two
    prices is missing, e.g. before its listing date.
    """
    hist = prices.loc[prices.index <= pd.Timestamp(asof)]
    if len(hist) < lookback + skip + 1:
        return pd.Series(np.nan, index=prices.columns, name="momentum")
    end = hist.iloc[len(hist) - 1 - skip]
    start = hist.iloc[len(hist) - 1 - skip - lookback]
    return (end / start - 1.0).rename("momentum")


def prepare_scores(scores: pd.DataFrame | None, score_col: str = "overall") -> pd.DataFrame:
    """Clean a scores table (``text/scoring.py``) for use in signals.

    Parses ``available_date``, drops rows without a valid score and keeps one
    row per ``accession`` (the most recently scored one if ``scored_at`` exists).
    """
    cols = ["ticker", "accession", "available_date", score_col]
    if scores is None or scores.empty:
        return pd.DataFrame(columns=cols)
    df = scores.copy()
    df["available_date"] = pd.to_datetime(df["available_date"]).dt.normalize()
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")
    df = df.dropna(subset=["ticker", "available_date", score_col])
    if "accession" in df.columns:
        if "scored_at" in df.columns:
            df = df.sort_values("scored_at")
        df = df.drop_duplicates("accession", keep="last")
    return df.sort_values(["ticker", "available_date"]).reset_index(drop=True)


def text_signal(
    scores: pd.DataFrame | None,
    asof: pd.Timestamp,
    max_age_days: int = 120,
    score_col: str = "overall",
) -> pd.Series:
    """Latest text score per ticker known at the close of ``asof``: the ``overall`` score of the
    most recent filing with ``available_date <= asof``.

    The value is NaN when the latest filing is older than ``max_age_days``
    calendar days (a press release is considered stale after ~one quarter).
    Index = tickers that have at least one filing; callers reindex as needed.
    """
    df = prepare_scores(scores, score_col)
    asof = pd.Timestamp(asof)
    df = df[df["available_date"] <= asof]  # point-in-time filter
    if df.empty:
        return pd.Series(dtype=float, name="text")
    last = df.sort_values(["ticker", "available_date"]).groupby("ticker").tail(1).set_index("ticker")
    value = last[score_col].astype(float)
    age = (asof - last["available_date"]).dt.days
    value[age > max_age_days] = np.nan
    return value.rename("text")
