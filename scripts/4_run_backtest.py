"""Run every strategy variant and benchmark, write outputs/backtest/<universe>/*.

Usage:
    uv run python scripts/4_run_backtest.py                      # active universe (config.yaml)
    uv run python scripts/4_run_backtest.py --universe sp500 ndx top30
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from llmquant.analysis.event_study import event_study
from llmquant.analysis.metrics import default_periods, metrics_table, sharpe_diff_test
from llmquant.config import Config, load_config
from llmquant.data.prices import load_universe_and_benchmarks
from llmquant.data.universe import load_universe
from llmquant.strategy.backtest import (
    resolve_backtest_end,
    run_all,
    sensitivity_grid,
    slugify,
)
from llmquant.text.scoring import load_scores

logger = logging.getLogger("run_backtest")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--universe", nargs="*", help="universes to run (default: the active one)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    base = load_config()
    for name in args.universe or [base.universe_name]:
        run_universe(base.with_universe(name), args)


def run_universe(cfg: Config, args: argparse.Namespace) -> None:
    logger.info("universe %s", cfg.universe_name)
    prices, bench = load_universe_and_benchmarks(cfg)
    scores = load_scores(cfg)  # real releases only, configured LLM model / prompt version
    out_dir = cfg.backtest_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    market_name = next(iter(bench.columns), None)  # the index ETF: SPY, QQQ

    run = run_all(prices, bench, scores, cfg)
    returns = run.returns_frame()
    returns.to_parquet(out_dir / "returns.parquet")
    pd.DataFrame({n: r.turnover for n, r in run.results.items()}).to_parquet(out_dir / "turnover.parquet")
    for name, res in run.results.items():
        res.weights.to_parquet(out_dir / f"weights_{slugify(name)}.parquet")

    end = resolve_backtest_end(cfg, prices.index)
    periods = default_periods(cfg, end)
    table = metrics_table(returns, periods, benchmark_name=market_name)
    table.to_csv(out_dir / "metrics.csv")

    # Does adding text change the Sharpe ratio vs momentum alone? (Jobson-Korkie-Memmel)
    tests = []
    for name in returns.columns:
        if name.startswith(("B -", "C -")) and "A - Momentum" in returns:
            for pname, (p_start, p_end) in periods.items():
                sub = returns.loc[p_start:p_end]
                tests.append({"Période": pname, "Stratégie": name, "vs": "A - Momentum",
                              **sharpe_diff_test(sub[name], sub["A - Momentum"])})
    pd.DataFrame(tests).to_csv(out_dir / "sharpe_tests.csv", index=False)

    start = cfg.dates["backtest_start"]
    market = bench[market_name] if market_name else None
    if market is not None and not scores.empty:
        es = event_study(prices, market, scores, horizon=60, start=start, end=end)
        es.to_parquet(out_dir / "event_study.parquet")

    if not args.skip_sensitivity:
        # Calibration window only (sensitivity_grid refuses OOS dates): choose parameters here.
        weights = [0.0] if scores.empty else [0.0, 0.25, 0.5, 0.75, 1.0]  # sans notes, momentum seul
        grid = sensitivity_grid(prices, scores, cfg, llm_weights=weights)
        grid.stack().rename("sharpe").reset_index().to_parquet(out_dir / "sensitivity.parquet")

    cols = ["CAGR", "Volatilité", "Sharpe", "Max drawdown", "Alpha annualisé", "Information ratio", "t-stat excès (NW)"]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        print(table[[c for c in cols if c in table]].to_string())
        if tests:
            print("\nSharpe difference vs A (Jobson-Korkie-Memmel):")
            print(pd.DataFrame(tests).set_index(["Période", "Stratégie"])[["Différence", "z", "p-value"]].to_string())
    u = load_universe(cfg)
    if not u.is_fixed:
        cov = u.coverage(run.results["A - Momentum"].weights.index)
        cov.to_csv(out_dir / "coverage.csv")
        print(f"\nIndex members with prices: {cov['couverture'].mean():.1%} on average "
              f"({cov['couverture'].min():.1%} min, {cov.index[cov['couverture'].argmin()].date()})")
    print(f"\nOutputs written to {Path(out_dir).relative_to(cfg.outputs_dir.parent)}/")


if __name__ == "__main__":
    main()
