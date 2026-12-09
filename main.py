"""Production script: daily portfolio weights of the LLM-enhanced strategy.

Every run:
  1. downloads the latest prices (universe + ETF benchmarks) with yfinance;
  2. checks SEC EDGAR for new earnings press releases (8-K item 2.02) and downloads them;
  3. scores the new releases with the LLM (a release without score gets the neutral rank);
  4. computes the signals as of the last close and the target weights;
  5. writes outputs/weights/<universe>/weights_YYYY-MM-DD.csv, latest.csv and a JSON summary.

Only the stocks that are in the index on the rebalance date are eligible (point in time).

The strategy rebalances on the first trading day of each month: on other days the file contains
the weights decided at the last rebalance (``--rebalance-now`` recomputes them for today).

Usage:
    uv run python main.py                          # hybrid strategy (C), LLM scores, active universe
    uv run python main.py --universe ndx           # Nasdaq-100
    uv run python main.py --variant A              # momentum only
    uv run python main.py --offline                # use cached data only
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime

import pandas as pd

from llmquant.config import load_config
from llmquant.data.edgar import earnings_releases, fetch_earnings_filings
from llmquant.data.prices import load_universe_and_benchmarks
from llmquant.data.universe import load_universe
from llmquant.strategy.backtest import (
    StrategySpec,
    rebalance_dates,
    target_portfolio,
    universe_of,
)
from llmquant.text.scoring import load_scores, score_filings

log = logging.getLogger("main")

VARIANTS = {"A": "A - Momentum", "B": "B - Texte seul", "C": "C - Hybride"}


def update_data(cfg) -> None:
    """Latest prices, and new earnings releases of the current index members."""
    log.info("downloading prices")
    load_universe_and_benchmarks(cfg, refresh=True)
    log.info("checking SEC EDGAR for new earnings releases of current members")
    u = load_universe(cfg)
    current = sorted(u.members(pd.Timestamp.today()))
    since = str((pd.Timestamp.today() - pd.Timedelta(days=200)).date())  # couvre largement le dernier trimestre
    fetch_earnings_filings(current, since, None, cfg)


def update_scores(cfg) -> None:
    """Score the releases that have no LLM score yet."""
    try:
        score_filings(earnings_releases(cfg), cfg=cfg)
    except Exception as e:  # noqa: BLE001 - production run, logged
        # sans llm on garde les notes existantes, un communiqué non noté reçoit le rang neutre
        log.warning("LLM scoring unavailable (%s): using the scores already computed", e)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--universe", help="sp500, ndx, top30 (default: config.yaml)")
    parser.add_argument("--variant", choices=list(VARIANTS), default="C")
    parser.add_argument("--date", help="as-of date (default: last available close)")
    parser.add_argument("--offline", action="store_true", help="do not download anything")
    parser.add_argument("--rebalance-now", action="store_true", help="recompute weights for the as-of date")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(universe=args.universe)

    # 1. données à jour et notes des nouveaux communiqués
    if not args.offline:
        update_data(cfg)
        if args.variant != "A":
            update_scores(cfg)

    # 2. portefeuille décidé au dernier rééquilibrage (premier jour de bourse du mois)
    prices, _ = load_universe_and_benchmarks(cfg)
    asof = pd.Timestamp(args.date) if args.date else prices.index[-1]
    asof = prices.index[prices.index <= asof][-1]
    rebal = asof if args.rebalance_now else rebalance_dates(prices.index, prices.index[0], asof)[-1]

    llm_weight = {"A": 0.0, "B": 1.0, "C": float(cfg.strategy["llm_weight"])}[args.variant]
    spec = StrategySpec(VARIANTS[args.variant], llm_weight).resolved(cfg)
    scores = load_scores(cfg)
    universe = universe_of(cfg)
    members = universe.members(rebal) if universe is not None else None
    port = target_portfolio(prices, scores, spec, rebal, members)

    # 3. fichiers de poids, un par jour plus latest.csv et un résumé json
    out = port.reset_index().sort_values("rank")
    out.insert(0, "date", asof.date().isoformat())
    out.insert(1, "rebalance_date", rebal.date().isoformat())
    out = out.rename(columns={"text": "text_score"})
    cols = ["date", "rebalance_date", "ticker", "weight", "momentum", "text_score", "composite", "rank"]
    out = out[cols]

    folder = cfg.outputs_dir / "weights" / cfg.universe_name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"weights_{asof.date().isoformat()}.csv"
    out.to_csv(path, index=False, float_format="%.6f")
    out.to_csv(folder / "latest.csv", index=False, float_format="%.6f")
    held = out[out["weight"] > 0]
    summary = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "asof": asof.date().isoformat(),
        "rebalance_date": rebal.date().isoformat(),
        "universe": cfg.universe_name,
        "strategy": spec.name,
        "llm_weight": llm_weight,
        "model": cfg.llm["model"],
        "n_positions": int(len(held)),
        "weights": {r.ticker: round(float(r.weight), 6) for r in held.itertuples()},
    }
    (folder / "latest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{cfg.universe_name} | {spec.name} | {summary['model']} | as of {asof.date()} "
          f"(rebalanced {rebal.date()})")
    print(held[["ticker", "weight", "momentum", "text_score", "composite"]].to_string(index=False))
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
