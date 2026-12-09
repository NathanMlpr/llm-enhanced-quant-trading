"""Synthetic-data tests of the strategy / backtest layer."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from synthetic import synthetic_prices, synthetic_scores

from llmquant.analysis.event_study import event_cars, event_study
from llmquant.analysis.metrics import compute_metrics, metrics_table, sharpe_diff_test
from llmquant.config import load_config
from llmquant.strategy.backtest import (
    StrategySpec,
    rebalance_dates,
    run_all,
    run_backtest,
    sensitivity_grid,
)
from llmquant.strategy.portfolio import cap_weights, combine_scores, select_weights
from llmquant.strategy.signals import momentum_signal, text_signal

CFG = load_config(universe="top30")  # fixed list: every synthetic ticker is eligible


def spec(**kw) -> StrategySpec:
    base = dict(name="test", llm_weight=0.0, top_k=1, weighting="equal", max_weight=1.0,
                lookback=63, skip=0, max_age_days=120, cost_bps=0.0)
    base.update(kw)
    return StrategySpec(**base)


def trend_prices(drifts: dict[str, float], start="2018-01-01", end="2019-12-31") -> pd.DataFrame:
    idx = pd.bdate_range(start, end, name="date")
    t = np.arange(len(idx))
    return pd.DataFrame({k: 100 * np.exp(d * t) for k, d in drifts.items()}, index=idx)


# (a) no look-ahead on text scores ------------------------------------------------
def test_future_score_does_not_affect_past_weights():
    prices = trend_prices({"X": -0.001, "Y": 0.0005, "Z": 0.001})
    base = pd.DataFrame({
        "ticker": ["X", "Y", "Z"], "accession": ["x0", "y0", "z0"],
        "available_date": pd.Timestamp("2018-12-03"), "overall": [-0.9, 0.5, 0.0],
    })
    # X becomes the best-scored stock, but only from 2019-03-15 on.
    future = pd.DataFrame({"ticker": ["X"], "accession": ["x1"],
                           "available_date": [pd.Timestamp("2019-03-15")], "overall": [0.9]})
    s = spec(llm_weight=1.0)
    with_future = run_backtest(prices, pd.concat([base, future]), s, CFG, "2019-01-01", "2019-04-30")
    without = run_backtest(prices, base, s, CFG, "2019-01-01", "2019-04-30")

    before = with_future.weights.index < pd.Timestamp("2019-03-15")
    pd.testing.assert_frame_equal(with_future.weights[before], without.weights[before])
    assert (with_future.weights.loc[before, "Y"] == 1.0).all()
    # ...and the score is used as soon as it is available (April rebalance).
    assert with_future.weights.loc["2019-04-01", "X"] == 1.0
    # Daily returns before the first post-announcement rebalance are identical too.
    cut = pd.Timestamp("2019-04-01")
    pd.testing.assert_series_equal(with_future.returns[:cut], without.returns[:cut])


def test_score_available_on_rebalance_day_is_used_but_not_the_day_after():
    prices = trend_prices({"X": -0.001, "Y": 0.0005})
    base = pd.DataFrame({"ticker": ["X", "Y"], "accession": ["x0", "y0"],
                         "available_date": pd.Timestamp("2018-12-03"), "overall": [-0.5, 0.5]})
    for day, expected in [("2019-04-01", 1.0), ("2019-04-02", 0.0)]:
        new = pd.DataFrame({"ticker": ["X"], "accession": ["x1"],
                            "available_date": [pd.Timestamp(day)], "overall": [0.9]})
        res = run_backtest(prices, pd.concat([base, new]), spec(llm_weight=1.0), CFG, "2019-01-01", "2019-04-30")
        assert res.weights.loc["2019-04-01", "X"] == expected


def test_text_signal_point_in_time_and_age():
    sc = pd.DataFrame({"ticker": ["A", "A", "B"], "accession": ["a1", "a2", "b1"],
                       "available_date": pd.to_datetime(["2019-01-10", "2019-04-10", "2019-01-10"]),
                       "overall": [0.2, 0.6, -0.3]})
    lvl = text_signal(sc, pd.Timestamp("2019-04-09"), 120)
    assert lvl["A"] == 0.2 and lvl["B"] == -0.3
    assert text_signal(sc, pd.Timestamp("2019-04-10"), 120)["A"] == 0.6
    assert np.isnan(text_signal(sc, pd.Timestamp("2019-06-01"), 120)["B"])  # stale (> 120 days)


# (b) weight constraints ----------------------------------------------------------
def test_weights_long_only_sum_to_one_and_capped():
    tickers = [f"T{i:02d}" for i in range(30)]
    prices = synthetic_prices(tickers, end="2020-12-31")
    scores = synthetic_scores(prices)
    res = run_backtest(prices, scores, spec(llm_weight=0.5, top_k=10, weighting="score", max_weight=0.11,
                                            cost_bps=10), CFG, "2019-01-01", "2020-12-31")
    w = res.weights
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    assert (w >= 0).all().all()
    assert (w <= 0.11 + 1e-12).all().all()
    assert ((w > 0).sum(axis=1) == 10).all()
    assert (w == 0.11).any().any()  # the cap actually binds in this setup


def test_cap_weights_redistributes_proportionally():
    w = cap_weights(pd.Series([10.0, 1, 1, 1, 1], index=list("abcde")), 0.3)
    assert w.sum() == pytest.approx(1.0)
    assert w["a"] == pytest.approx(0.3)
    np.testing.assert_allclose(w[list("bcde")], 0.175)


def test_score_weighting_is_proportional_to_composite():
    comp = pd.Series({"a": 1.0, "b": 0.75, "c": 0.5, "d": 0.25, "e": 0.0})
    w = select_weights(comp, top_k=3, weighting="score", max_weight=1.0)
    assert list(w.index) == ["a", "b", "c"]
    np.testing.assert_allclose(w.to_numpy(), np.array([1.0, 0.75, 0.5]) / 2.25)


def test_missing_text_gets_neutral_rank():
    mom = pd.Series({"a": 0.1, "b": 0.2, "c": 0.3})
    txt = pd.Series({"a": 0.9, "c": -0.9})
    comp = combine_scores(mom, txt, llm_weight=1.0)
    assert comp.to_dict() == {"a": 1.0, "b": 0.5, "c": 0.0}


# (c) single-asset buy & hold -----------------------------------------------------
def test_single_asset_buy_and_hold():
    prices = synthetic_prices(["ONLY"], end="2020-12-31")
    res = run_backtest(prices, None, spec(), CFG, "2019-01-01", "2020-12-31")
    asset = prices["ONLY"].pct_change().reindex(res.returns.index)
    np.testing.assert_allclose(res.returns, asset, atol=1e-12)
    first = rebalance_dates(prices.index, "2019-01-01", "2020-12-31")[0]
    total = (1 + res.returns).prod()
    assert total == pytest.approx(prices["ONLY"].iloc[-1] / prices["ONLY"].loc[first])
    assert res.turnover.iloc[0] == pytest.approx(1.0)
    np.testing.assert_allclose(res.turnover.iloc[1:], 0.0, atol=1e-12)


def test_weights_drift_between_rebalances():
    prices = trend_prices({"U": 0.002, "D": -0.002}, end="2019-03-29")
    res = run_backtest(prices, None, spec(top_k=2), CFG, "2019-01-01", "2019-03-29")
    t0, t1 = res.weights.index[:2]
    growth = prices.loc[t1] / prices.loc[t0]
    drifted = 0.5 * growth / (0.5 * growth).sum()
    assert res.turnover[t1] == pytest.approx(float((0.5 - drifted).abs().sum()))


# (d) transaction costs -----------------------------------------------------------
def test_costs_equal_cost_bps_times_turnover():
    prices = synthetic_prices([f"T{i}" for i in range(6)], end="2020-12-31", seed=3)
    s0 = spec(top_k=2)
    free = run_backtest(prices, None, s0, CFG, "2019-01-01", "2020-12-31")
    paid = run_backtest(prices, None, spec(top_k=2, cost_bps=10), CFG, "2019-01-01", "2020-12-31")
    pd.testing.assert_series_equal(free.gross_returns, paid.gross_returns)
    idx = paid.returns.index
    cost = pd.Series(0.0, index=idx)
    for d, to in paid.turnover.items():
        nxt = idx[idx > d]
        if len(nxt):
            cost[nxt[0]] = 10 / 1e4 * to
    np.testing.assert_allclose(1 + paid.returns, (1 - cost) * (1 + paid.gross_returns), atol=1e-14)
    assert paid.turnover.sum() > 1  # momentum rotates names
    assert (1 + paid.returns).prod() < (1 + free.returns).prod()


# (e) metrics on known series -----------------------------------------------------
def test_metrics_constant_return():
    idx = pd.bdate_range("2019-01-01", periods=504)
    r = pd.Series(0.001, index=idx)
    m = compute_metrics(r)
    assert m["Rendement total"] == pytest.approx(1.001**504 - 1)
    assert m["CAGR"] == pytest.approx(1.001**252 - 1)
    assert m["Volatilité"] == pytest.approx(0.0, abs=1e-12)
    assert m["Max drawdown"] == 0.0
    assert m["Mois positifs"] == 1.0


def test_metrics_drawdown_and_benchmark():
    idx = pd.bdate_range("2019-01-01", periods=4)
    r = pd.Series([0.10, -0.50, 0.20, 0.0], index=idx)
    assert compute_metrics(r)["Max drawdown"] == pytest.approx(-0.5)
    rng = np.random.default_rng(0)
    b = pd.Series(rng.normal(0, 0.01, 1000), index=pd.bdate_range("2019-01-01", periods=1000))
    m = compute_metrics(2 * b + 0.0001, benchmark=b)
    assert m["Beta"] == pytest.approx(2.0)
    assert m["Alpha annualisé"] == pytest.approx(0.0001 * 252)


def test_metrics_table_and_sharpe_test():
    prices = synthetic_prices(["A", "B"], end="2020-12-31")
    rets = prices.pct_change().dropna()
    tab = metrics_table({"A": rets["A"], "SPY": rets["B"]},
                        {"Total": ("2018-01-01", "2020-12-31"), "2020": ("2020-01-01", "2020-12-31")})
    assert set(tab.index.get_level_values(0)) == {"Total", "2020"}
    assert np.isfinite(tab.loc[("Total", "A"), "Information ratio"])
    same = sharpe_diff_test(rets["A"], rets["A"])
    assert same["z"] == 0.0 and same["p-value"] == 1.0
    assert 0 <= sharpe_diff_test(rets["A"], rets["B"])["p-value"] <= 1


# (f) momentum only uses past prices ----------------------------------------------
def test_momentum_uses_only_past_prices():
    prices = synthetic_prices(["A", "B", "C"], end="2019-12-31")
    asof = pd.Timestamp("2019-06-03")
    mom = momentum_signal(prices, asof, lookback=63, skip=0)
    hist = prices.loc[:asof]
    np.testing.assert_allclose(mom, hist.iloc[-1] / hist.iloc[-64] - 1)
    shocked = prices.copy()
    shocked.loc[shocked.index > asof] *= 10.0
    pd.testing.assert_series_equal(mom, momentum_signal(shocked, asof, 63, 0))
    skip = momentum_signal(prices, asof, lookback=63, skip=21)
    np.testing.assert_allclose(skip, hist.iloc[-22] / hist.iloc[-85] - 1)


def test_unlisted_ticker_is_not_eligible():
    prices = synthetic_prices(["OLD", "NEW"], end="2019-12-31")
    prices.loc[: "2019-05-15", "NEW"] = np.nan  # listed mid-May 2019
    res = run_backtest(prices, None, spec(top_k=2), CFG, "2019-01-01", "2019-12-31")
    w = res.weights
    assert (w.loc[: "2019-08-01", "NEW"] == 0).all()  # needs 63 days of history
    assert (w.loc["2019-09-01":, "NEW"] == 0.5).all()
    assert np.isfinite(res.returns).all()


# run_all, sensitivity and event study --------------------------------------------
def test_run_all_and_sensitivity():
    tickers = [f"T{i:02d}" for i in range(15)]
    prices = synthetic_prices(tickers, end="2023-06-30")
    bench = synthetic_prices(["SPY", "QQQ"], end="2023-06-30", seed=9)
    out = run_all(prices, bench, synthetic_scores(prices), CFG)
    names = set(out.returns)
    assert {"A - Momentum", "B - LLM", "C - Hybride LLM", "Univers équipondéré", "SPY"} <= names
    assert "B - LLM" not in run_all(prices, bench, None, CFG).returns  # no scores -> B and C skipped
    frame = out.returns_frame()
    assert frame.notna().all().all()
    grid = sensitivity_grid(prices, synthetic_scores(prices), CFG, [0.0, 1.0], [3, 5])
    assert grid.shape == (2, 2) and grid.notna().all().all()
    with pytest.raises(ValueError):
        sensitivity_grid(prices, None, CFG, [0.0], [3], period=("2019-01-01", "2023-06-30"))


def test_event_study_car_starts_the_day_after():
    idx = pd.bdate_range("2019-01-01", periods=100)
    mkt = pd.Series(100.0, index=idx)
    px = pd.DataFrame({"A": 100.0}, index=idx)
    px.loc[idx[10]:, "A"] = 110.0  # jump ON the release day: not tradable, excluded
    px.loc[idx[11]:, "A"] = 121.0  # +10% the day after
    ev = pd.DataFrame({"ticker": ["A"], "accession": ["a"], "available_date": [idx[10]], "overall": [0.5]})
    cars = event_cars(px, mkt, ev, horizon=20)
    assert cars.loc[0, 1] == pytest.approx(0.10) and cars.loc[0, 20] == pytest.approx(0.10)
    tidy = event_study(px, mkt, ev, horizon=20)
    assert set(tidy.columns) == {"quantile", "day", "mean_car", "sem", "n"}


def test_backtest_end_latest_and_default_periods():
    import copy

    from llmquant.analysis.metrics import default_periods
    from llmquant.config import Config
    from llmquant.strategy.backtest import resolve_backtest_end

    idx = pd.bdate_range("2018-01-01", "2026-11-20")
    for value in (None, "latest"):
        raw = copy.deepcopy(CFG.raw)
        raw["dates"]["backtest_end"] = value
        raw["llm"] = {**raw["llm"], "knowledge_cutoff": "2025-05-31"}
        cfg = Config(raw)
        end = resolve_backtest_end(cfg, idx)
        assert end == pd.Timestamp("2026-11-20")
        periods = default_periods(cfg, end)
        assert periods["Hors échantillon 2023-2026"] == ("2023-01-01", "2026-11-20")
        assert periods["Après coupure du LLM (juin 2025 →)"] == ("2025-06-01", "2026-11-20")
        assert periods["Calibrage 2019-2022"] == ("2019-01-01", "2022-12-31")


def test_run_all_skips_empty_llm_scores():
    prices = synthetic_prices([f"T{i}" for i in range(8)], end="2020-06-30")
    bench = synthetic_prices(["SPY"], end="2020-06-30", seed=4)
    empty = pd.DataFrame(columns=["ticker", "accession", "available_date", "overall"])
    out = run_all(prices, bench, empty, CFG)
    assert not any("LLM" in n for n in out.returns)
    assert {"A - Momentum", "Univers équipondéré", "SPY"} <= set(out.returns)
