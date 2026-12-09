"""Performance metrics and statistical tests on daily return series.

Conventions: daily simple returns, 252 trading days per year, ``rf`` is an
annual risk-free rate converted to a daily rate ``(1 + rf) ** (1/252) - 1``.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from llmquant.config import Config

TRADING_DAYS = 252


def _div(a: float, b: float) -> float:
    return float(a / b) if b and np.isfinite(b) and abs(b) > 1e-15 else float("nan")


def newey_west_tstat(x: pd.Series | np.ndarray, lags: int | None = None) -> float:
    """t-stat of the mean of ``x`` with a Newey-West (HAC) standard error.

    Daily excess returns are slightly autocorrelated and heteroskedastic, so
    the naive ``mean / (std / sqrt(T))`` overstates significance. Bartlett
    kernel, default lag ``floor(4 (T/100)^(2/9))``.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    lags = int(4 * (n / 100) ** (2 / 9)) if lags is None else lags
    e = x - x.mean()
    lrv = e @ e / n
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return _div(x.mean(), math.sqrt(lrv / n)) if lrv > 0 else float("nan")


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough loss of the equity curve (negative number)."""
    equity = np.concatenate([[1.0], (1.0 + returns.to_numpy()).cumprod()])
    peak = np.maximum.accumulate(equity)
    return float((equity / peak - 1.0).min())


def compute_metrics(returns: pd.Series, benchmark: pd.Series | None = None, rf: float = 0.0) -> dict[str, float]:
    """Standard performance metrics of a daily return series.

    Absolute: total return, CAGR ``(1+TR)^(252/T) - 1``, annualised volatility,
    Sharpe ``mean(r - rf) / std(r - rf) * sqrt(252)``, Sortino (downside
    deviation of excess returns), max drawdown, Calmar = CAGR / |MDD|, share
    of positive calendar months.

    Relative to ``benchmark`` (dates aligned): OLS of excess returns
    ``r - rf = alpha + beta (b - rf) + e`` gives beta and the annualised alpha
    (``252 * alpha``); information ratio = ``mean(r - b) / std(r - b) * sqrt(252)``;
    t-stats (Newey-West) of the daily alpha and of the mean active return ``r - b``.
    """
    r = returns.dropna().astype(float)
    rf_d = (1.0 + rf) ** (1 / TRADING_DAYS) - 1.0
    n = len(r)
    out: dict[str, float] = {}
    if n == 0:
        return out
    ex = r - rf_d
    total = float((1.0 + r).prod() - 1.0)
    cagr = (1.0 + total) ** (TRADING_DAYS / n) - 1.0 if total > -1 else -1.0
    vol = float(r.std(ddof=1) * math.sqrt(TRADING_DAYS)) if n > 1 else float("nan")
    downside = math.sqrt(float((np.minimum(ex, 0.0) ** 2).mean())) * math.sqrt(TRADING_DAYS)
    mdd = max_drawdown(r)
    monthly = (1.0 + r).groupby(r.index.to_period("M")).prod() - 1.0
    out.update({
        "Rendement total": total,
        "CAGR": cagr,
        "Volatilité": vol,
        "Sharpe": _div(ex.mean() * math.sqrt(TRADING_DAYS), ex.std(ddof=1)) if n > 1 else float("nan"),
        "Sortino": _div(ex.mean() * TRADING_DAYS, downside),
        "Max drawdown": mdd,
        "Calmar": _div(cagr, abs(mdd)),
        "Mois positifs": float((monthly > 0).mean()),
    })
    if benchmark is not None:
        df = pd.concat([r, benchmark.astype(float)], axis=1, join="inner").dropna()
        if len(df) > 2:
            y, x = df.iloc[:, 0] - rf_d, df.iloc[:, 1] - rf_d
            beta = _div(np.cov(y, x, ddof=1)[0, 1], x.var(ddof=1))
            alpha_d = y.mean() - beta * x.mean()
            active = df.iloc[:, 0] - df.iloc[:, 1]
            out.update({
                "Beta": beta,
                "Alpha annualisé": alpha_d * TRADING_DAYS,
                "t-stat alpha (NW)": newey_west_tstat(y - beta * x),
                "Tracking error": float(active.std(ddof=1) * math.sqrt(TRADING_DAYS)),
                "Information ratio": _div(active.mean() * math.sqrt(TRADING_DAYS), active.std(ddof=1)),
                "t-stat excès (NW)": newey_west_tstat(active),
            })
    return out


MONTHS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet",
             "août", "septembre", "octobre", "novembre", "décembre"]


def default_periods(cfg: Config, end: str | pd.Timestamp | None = None) -> dict[str, tuple[str, str]]:
    """Evaluation windows: full sample, calibration, out-of-sample, after the LLM cutoff.

    * Calibration = ``backtest_start`` .. day before ``oos_start`` (parameters
      may only be chosen here, see ``sensitivity_grid``).
    * Out of sample = ``oos_start`` .. end.
    * After the LLM cutoff = first day of the month following
      ``llm.knowledge_cutoff`` .. end: the model cannot have seen these
      returns (nor the market's reaction to the releases) during training, so
      this window is free of look-ahead contamination. It is short, so its
      statistics are noisy.
    ``end`` defaults to ``dates.backtest_end`` (``null``/``"latest"`` = last price date).
    """
    from llmquant.strategy.backtest import resolve_backtest_end

    d = cfg.dates
    start = pd.Timestamp(d["backtest_start"])
    stop = pd.Timestamp(end) if end is not None else resolve_backtest_end(cfg)
    oos = pd.Timestamp(d["oos_start"])
    fmt = lambda t: str(t.date())  # noqa: E731
    periods = {
        "Total": (fmt(start), fmt(stop)),
        f"Calibrage {start.year}-{oos.year - 1}": (fmt(start), fmt(oos - pd.Timedelta(days=1))),
        f"Hors échantillon {oos.year}-{stop.year}": (fmt(oos), fmt(stop)),
    }
    cutoff = cfg.llm.get("knowledge_cutoff")
    if cutoff:
        post = pd.Timestamp(cutoff).normalize() + pd.offsets.MonthBegin(1)
        if post < stop:
            periods[f"Après coupure du LLM ({MONTHS_FR[post.month - 1]} {post.year} →)"] = (fmt(post), fmt(stop))
    return periods


def metrics_table(
    returns_dict: dict[str, pd.Series] | pd.DataFrame,
    periods: dict[str, tuple[str, str]] | None = None,
    benchmark_name: str | None = "SPY",
    rf: float = 0.0,
) -> pd.DataFrame:
    """Metrics for every series and period; rows = (period, strategy), columns = metrics.

    The benchmark (``benchmark_name``, must be one of the series) is sliced on
    the same period. Periods only slice the returns: the strategies are run
    once over the whole sample with fixed parameters, so the OOS slice is a
    genuine out-of-sample evaluation as long as parameters were not tuned on it.
    """
    data = pd.DataFrame(returns_dict)
    if periods is None:
        periods = {"Total": (str(data.index.min().date()), str(data.index.max().date()))}
    rows = []
    for pname, (start, end) in periods.items():
        sub = data.loc[pd.Timestamp(start):pd.Timestamp(end)]
        bench = sub[benchmark_name] if benchmark_name in sub.columns else None
        for col in sub.columns:
            m = compute_metrics(sub[col], None if col == benchmark_name else bench, rf)
            rows.append({"Période": pname, "Stratégie": col, **m})
    return pd.DataFrame(rows).set_index(["Période", "Stratégie"])


def sharpe_diff_test(r1: pd.Series, r2: pd.Series) -> dict[str, float]:
    """Is the Sharpe ratio of ``r1`` different from that of ``r2``? (Jobson-Korkie / Memmel 2003).

    With daily Sharpe ratios ``s1, s2``, the correlation ``rho`` between the
    two series and ``T`` common days, the statistic
    ``z = (s1 - s2) / sqrt(V)``, ``V = [2 (1 - rho) + 0.5 (s1^2 + s2^2 - 2 s1 s2 rho^2)] / T``
    is approximately N(0, 1) under H0: equal Sharpe ratios. Two-sided p-value.
    Caveat: the test assumes i.i.d. normal returns; fat tails and volatility
    clustering make it somewhat optimistic (Ledoit-Wolf 2008 is the robust
    alternative). Highly correlated strategies (A vs C) help its power.
    """
    df = pd.concat([r1, r2], axis=1, join="inner").dropna()
    a, b = df.iloc[:, 0], df.iloc[:, 1]
    t = len(df)
    s1, s2 = _div(a.mean(), a.std(ddof=1)), _div(b.mean(), b.std(ddof=1))
    rho = float(np.corrcoef(a, b)[0, 1])
    v = (2 * (1 - rho) + 0.5 * (s1**2 + s2**2 - 2 * s1 * s2 * rho**2)) / t
    z = _div(s1 - s2, math.sqrt(v)) if v > 0 else 0.0
    return {
        "Sharpe 1": s1 * math.sqrt(TRADING_DAYS),
        "Sharpe 2": s2 * math.sqrt(TRADING_DAYS),
        "Différence": (s1 - s2) * math.sqrt(TRADING_DAYS),
        "Corrélation": rho,
        "z": z,
        "p-value": float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else float("nan"),
        "Jours": float(t),
    }
