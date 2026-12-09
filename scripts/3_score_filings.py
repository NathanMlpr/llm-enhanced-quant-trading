"""Score the downloaded earnings press releases with the LLM (resumes where it stopped).

Releases of every configured universe are scored (``--universe`` to restrict).

Usage: uv run python scripts/3_score_filings.py [--limit 5] [--model ...]
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from llmquant.config import load_config
from llmquant.data.edgar import earnings_releases
from llmquant.text.scoring import cache_path, score_filings


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--limit", type=int, default=None, help="score at most N new filings")
    p.add_argument("--model", default=None, help="override the model of config.yaml")
    p.add_argument("--refresh", action="store_true", help="re-score cached filings")
    p.add_argument("--tickers", nargs="*", help="subset of tickers")
    p.add_argument("--universe", nargs="*", help="universes whose releases are scored (default: all)")
    p.add_argument("--concurrency", type=int, default=None, help="parallel LLM calls (default: config.yaml)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    cfg = load_config()
    if args.concurrency:
        cfg.raw["llm"] = {**cfg.raw["llm"], "max_concurrency": args.concurrency}
    print(f"LLM model: {args.model or cfg.llm['model']} | {cfg.llm['base_url']}")
    names = args.universe or cfg.universe_names
    filings = pd.concat([earnings_releases(cfg.with_universe(n)) for n in names])  # real releases only
    filings = filings.drop_duplicates("accession").sort_values("acceptance_datetime").reset_index(drop=True)
    if filings.empty:
        raise SystemExit("No filings: run scripts/2_fetch_data.py first.")
    filings = filings[filings["text_path"].notna()]
    if args.tickers:
        filings = filings[filings["ticker"].isin(args.tickers)]

    scores = score_filings(filings, cfg=cfg, refresh=args.refresh, limit=args.limit, model=args.model)
    print(f"\n{len(scores)} scored filings -> {cache_path(cfg)}")
    if len(scores):
        cols = ["tone", "guidance", "results", "risk", "overall", "confidence"]
        print(scores[cols].describe().round(3).to_string())
        print("\nMean overall by ticker:")
        print(scores.groupby("ticker")["overall"].mean().sort_values().round(3).to_string())


if __name__ == "__main__":
    main()
