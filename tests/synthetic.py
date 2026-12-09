"""Synthetic prices and scores for the tests (no network needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_prices(
    tickers: list[str], start: str = "2018-01-01", end: str = "2025-12-31", seed: int = 0,
    mu: float = 0.0003, sigma: float = 0.015,
) -> pd.DataFrame:
    """Geometric random walks on business days (wide frame, index named ``date``)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end, name="date")
    rets = rng.normal(mu, sigma, size=(len(idx), len(tickers)))
    return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=tickers)


def synthetic_scores(prices: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    """One random score per ticker and quarter (released ~25 days after quarter end)."""
    rng = np.random.default_rng(seed)
    quarter_ends = pd.date_range(prices.index[0], prices.index[-1], freq="QE")
    rows = []
    for t in prices.columns:
        for i, q in enumerate(quarter_ends):
            day = q + pd.Timedelta(days=int(20 + rng.integers(0, 15)))
            day = prices.index[min(prices.index.searchsorted(day), len(prices.index) - 1)]
            rows.append({
                "ticker": t, "accession": f"{t}-{i:03d}", "available_date": day, "scorer": "llm",
                "overall": float(np.clip(rng.normal(0.2, 0.4), -1, 1)),
            })
    return pd.DataFrame(rows)
