"""Point-in-time index universes: membership intervals, ticker mapping, backtest eligibility."""
from __future__ import annotations

import numpy as np
import pandas as pd

from llmquant.config import load_config
from llmquant.data.universe import (
    Universe,
    fixed_universe,
    intervals_from_snapshots,
    to_project_tickers,
    yahoo_ticker,
)
from llmquant.strategy.backtest import StrategySpec, run_backtest

T = pd.Timestamp


def test_intervals_from_snapshots():
    snaps = [(T("2018-01-01"), {"A", "B"}), (T("2019-01-01"), {"A", "C"}), (T("2020-01-01"), {"A", "B", "C"})]
    iv = intervals_from_snapshots(snaps).set_index(["symbol", "start"])["end"]
    assert iv[("B", T("2018-01-01"))] == T("2019-01-01")  # left, then came back
    assert pd.isna(iv[("B", T("2020-01-01"))])
    assert pd.isna(iv[("A", T("2018-01-01"))])
    assert iv.index.get_level_values("symbol").tolist().count("A") == 1


def test_renamed_symbol_is_one_company():
    assert yahoo_ticker("FB") == "META" and yahoo_ticker("GOOG") == "GOOGL" and yahoo_ticker("BRK.B") == "BRK-B"
    snaps = [(T("2021-01-01"), {"FB", "XOM"}), (T("2022-06-09"), {"META", "XOM"}), (T("2023-01-01"), {"META"})]
    out = to_project_tickers(intervals_from_snapshots(snaps), tradable={"META"})
    meta = out[out["ticker"] == "META"]
    assert len(meta) == 1 and meta["start"].iloc[0] == T("2021-01-01") and pd.isna(meta["end"].iloc[0])
    assert set(meta["symbol"].iloc[0].split("/")) == {"FB", "META"}
    assert out.set_index("ticker").loc["XOM", "status"] == "delisted"  # no prices in this toy case


def test_members_point_in_time():
    m = pd.DataFrame({"ticker": ["A", "B", "C"], "symbol": ["A", "B", "C"],
                      "start": [T("2018-01-01"), T("2018-01-01"), T("2019-06-03")],
                      "end": [pd.NaT, T("2019-06-03"), pd.NaT], "status": ["ok", "ok", "delisted"]})
    u = Universe("x", "X", m)
    assert u.members("2019-06-02") == {"A", "B"}
    assert u.members("2019-06-03") == {"A"}  # B left, C joined but has no prices
    assert u.members("2019-06-03", tradable_only=False) == {"A", "C"}
    assert u.tickers == ["A", "B"]
    assert u.windows(margin_days=10)["B"] == (T("2017-12-22"), T("2019-06-03"))
    assert not u.is_fixed and fixed_universe("f", "F", ["A"], {}).is_fixed


def test_backtest_only_holds_index_members():
    idx = pd.bdate_range("2018-01-01", "2019-12-31", name="date")
    t = np.arange(len(idx))
    # OUT is by far the best momentum stock but joins the index only in July 2019.
    prices = pd.DataFrame({"IN1": 100 * np.exp(0.0005 * t), "IN2": 100 * np.exp(0.0002 * t),
                           "OUT": 100 * np.exp(0.002 * t)}, index=idx)
    m = pd.DataFrame({"ticker": ["IN1", "IN2", "OUT"], "symbol": ["IN1", "IN2", "OUT"],
                      "start": [T("2017-01-01"), T("2017-01-01"), T("2019-07-01")],
                      "end": pd.NaT, "status": "ok"})
    spec = StrategySpec("t", 0.0, top_k=1, weighting="equal", max_weight=1.0, lookback=63, skip=0,
                        max_age_days=120, cost_bps=0.0)
    cfg = load_config(universe="top30")
    res = run_backtest(prices, None, spec, cfg, "2019-01-01", "2019-12-31", universe=Universe("x", "X", m))
    w = res.weights
    assert (w.loc[:"2019-06-30", "OUT"] == 0).all() and (w.loc[:"2019-06-30", "IN1"] == 1).all()
    assert (w.loc["2019-07-01":, "OUT"] == 1).all()
    free = run_backtest(prices, None, spec, cfg, "2019-01-01", "2019-12-31", universe=None)
    assert (free.weights["OUT"] == 1).all()


def test_config_universes():
    base = load_config()
    assert {"sp500", "ndx", "top30"} <= set(base.universe_names)
    ndx = load_config(universe="ndx")
    assert ndx.universe_name == "ndx" and next(iter(ndx.benchmarks)) == "QQQ"
    assert ndx.backtest_dir.name == "ndx"
    top30 = base.with_universe("top30")
    assert len(top30.universe) == 30 and top30.strategy["top_k"] == 10
