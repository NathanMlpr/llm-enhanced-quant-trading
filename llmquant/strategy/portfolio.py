"""From signals to portfolio weights.

Pipeline at each rebalance date (all inputs are point-in-time):

1. ``centile_rank``: each signal is turned into a cross-sectional rank in
   [0, 1] (0 = worst, 1 = best). Ranks make momentum (a return) and text
   scores (in [-1, 1]) comparable and insensitive to outliers.
2. ``combine_scores``: ``composite = (1 - w) * rank_momentum + w * rank_text``
   with ``w = llm_weight`` (A: w = 0, B: w = 1, C: w = 0.5).
3. ``select_weights``: keep the ``top_k`` best composites, long-only, weights
   summing to 1, either equal or proportional to the composite, with a cap.
"""
from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

Weighting = Literal["score", "equal"]
NEUTRAL_RANK = 0.5


def centile_rank(x: pd.Series) -> pd.Series:
    """Cross-sectional centile rank in [0, 1]: ``(rank - 1) / (n - 1)``.

    The worst value gets 0, the best 1, the median 0.5; ties share their
    average rank. NaN stays NaN. With fewer than 2 valid values the rank is
    undefined and set to the neutral 0.5.
    """
    valid = x.dropna()
    out = pd.Series(np.nan, index=x.index, dtype=float)
    if len(valid) < 2:
        out[valid.index] = NEUTRAL_RANK
        return out
    out[valid.index] = (valid.rank(method="average") - 1.0) / (len(valid) - 1.0)
    return out


def combine_scores(mom: pd.Series, txt: pd.Series | None, llm_weight: float) -> pd.Series:
    """Composite score in [0, 1] = weighted average of centile ranks.

    ``composite_i = (1 - llm_weight) * rank(momentum)_i + llm_weight * rank(text)_i``

    * The eligible set is the index of ``mom`` where momentum is not NaN (the
      stock has a price today and ``lookback`` days ago).
    * Text ranks are computed among eligible stocks that have a valid score;
      a stock without a valid (or with a stale) score gets the neutral rank
      0.5. This holds for C and also for B (``llm_weight = 1``): such a stock
      is neither favoured nor excluded, it sits in the middle of the ranking.
    """
    if not 0.0 <= llm_weight <= 1.0:
        raise ValueError("llm_weight must be in [0, 1]")
    mom = mom.dropna()
    mom_rank = centile_rank(mom)
    if txt is None:
        txt = pd.Series(dtype=float)
    txt_rank = centile_rank(txt.reindex(mom.index)).fillna(NEUTRAL_RANK)
    return ((1.0 - llm_weight) * mom_rank + llm_weight * txt_rank).rename("composite")


def cap_weights(raw: pd.Series, max_weight: float) -> pd.Series:
    """Normalise ``raw`` (>= 0) to sum to 1 with no weight above ``max_weight``.

    Iterative redistribution: capped names are fixed at ``max_weight`` and the
    excess is shared among the other names in proportion to their raw values;
    repeat until nobody exceeds the cap. If the cap is infeasible
    (``n * max_weight < 1``) the cap is ignored with a warning (equal weight
    would itself violate it).
    """
    n = len(raw)
    if n == 0:
        return raw.astype(float)
    if raw.sum() <= 0:
        raw = pd.Series(1.0, index=raw.index)
    w = raw / raw.sum()
    if n * max_weight < 1.0 - 1e-12:
        logger.warning("max_weight=%.3f infeasible with %d names; cap ignored", max_weight, n)
        return w
    capped = pd.Series(False, index=w.index)
    for _ in range(n):
        over = (w > max_weight + 1e-12) & ~capped
        if not over.any():
            break
        capped |= over
        free = ~capped
        remaining = 1.0 - max_weight * capped.sum()
        w[capped] = max_weight
        w[free] = remaining * raw[free] / raw[free].sum() if raw[free].sum() > 0 else remaining / free.sum()
    return w


def select_weights(
    composite: pd.Series,
    top_k: int,
    weighting: Weighting = "score",
    max_weight: float = 1.0,
    tiebreak: pd.Series | None = None,
) -> pd.Series:
    """Long-only top-k portfolio; returns weights (summing to 1) for selected tickers.

    * Selection: the ``top_k`` highest composites. Exact ties (frequent for B,
      where LLM scores are coarse and unscored stocks all sit at 0.5) are
      broken by ``tiebreak`` (the backtest passes the momentum rank), then by
      ticker name so the result is deterministic.
    * ``weighting="equal"``: ``w_i = 1 / k``.
    * ``weighting="score"``: ``w_i = composite_i / sum_j composite_j`` over the
      k selected names ("pondéré selon les notes"), then capped at
      ``max_weight`` with redistribution (see ``cap_weights``).
    """
    comp = composite.dropna()
    if comp.empty:
        return pd.Series(dtype=float, name="weight")
    order = pd.DataFrame({"c": comp, "t": (tiebreak.reindex(comp.index) if tiebreak is not None else 0.0)})
    order["t"] = order["t"].fillna(0.0)
    order = order.rename_axis("ticker").reset_index()
    order = order.sort_values(["c", "t", "ticker"], ascending=[False, False, True])
    chosen = comp.loc[order["ticker"].head(top_k)]
    if weighting == "equal":
        raw = pd.Series(1.0, index=chosen.index)
    elif weighting == "score":
        raw = chosen.clip(lower=0.0)
    else:
        raise ValueError(f"unknown weighting: {weighting!r}")
    return cap_weights(raw, max_weight).rename("weight")
