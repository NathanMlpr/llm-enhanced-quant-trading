"""Download prices (universe + benchmarks) and earnings press releases (8-K item 2.02).

Usage: uv run python scripts/2_fetch_data.py [--universe sp500 ndx] [--refresh-prices] [--refresh-filings]
       [--tickers AAPL MSFT] [--skip-prices] [--skip-filings] [--quiet]

For an index universe, releases are only downloaded while the company is in the index
(from 6 months before it joins to the day it leaves).
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from llmquant.config import load_config
from llmquant.data.edgar import fetch_earnings_filings
from llmquant.data.prices import load_universe_and_benchmarks
from llmquant.data.universe import load_universe


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--universe", nargs="*", help="universes to fetch (default: the active one)")
    p.add_argument("--tickers", nargs="*", help="subset of the universe (default: all)")
    p.add_argument("--quiet", action="store_true", help="no per-ticker table")
    p.add_argument("--refresh-prices", action="store_true")
    p.add_argument("--refresh-filings", action="store_true")
    p.add_argument("--skip-prices", action="store_true")
    p.add_argument("--skip-filings", action="store_true")
    p.add_argument("--end", default=None, help="last filing date (default: today)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)

    base = load_config()
    names = args.universe or [base.universe_name]
    start = base.dates["data_start"]
    tickers: list[str] = []
    windows: dict[str, tuple] = {}
    for name in names:
        u = load_universe(base, name)
        wins = {t: (pd.Timestamp(start), None) for t in u.tickers} if u.is_fixed else u.windows()
        for t, (a, b) in wins.items():
            if t in windows:  # union of the windows of several universes
                a0, b0 = windows[t]
                a = min(pd.Timestamp(a), pd.Timestamp(a0))
                b = None if b is None or b0 is None else max(pd.Timestamp(b), pd.Timestamp(b0))
            else:
                tickers.append(t)
            windows[t] = (a, b)
    if args.tickers:
        tickers = args.tickers

    for name in names if not args.skip_prices else []:
        cfg = base.with_universe(name)
        uni, bench = load_universe_and_benchmarks(cfg, refresh=args.refresh_prices)
        print(f"\nPrices: universe {uni.shape[1]} tickers, benchmarks {list(bench.columns)}, "
              f"{uni.index.min().date()} -> {uni.index.max().date()} ({len(uni)} days)")
        missing = [t for t in cfg.universe if t not in uni.columns]
        if missing:
            print(f"  MISSING prices: {missing}")
        first = uni.apply(lambda s: s.first_valid_index())
        late = first[first > pd.Timestamp(start) + pd.Timedelta(days=10)]
        if len(late):
            print(f"  late starts: {late.dt.date.to_dict()}")

    if not args.skip_filings:
        cfg = base
        f = fetch_earnings_filings(tickers, start, args.end, cfg, refresh=args.refresh_filings, windows=windows)
        print(f"\nFilings: {len(f)} total, filing_date {f['filing_date'].min().date()} -> "
              f"{f['filing_date'].max().date()}, median text length {int(f['n_chars'].median()):,} chars")
        per_year = f.assign(year=f["filing_date"].dt.year).pivot_table(
            index="ticker", columns="year", values="accession", aggfunc="count", fill_value=0)
        per_year["total"] = per_year.sum(axis=1)
        if not args.quiet:
            print(per_year.reindex(tickers).fillna(0).astype(int).to_string())
        print("\ndoc types:", f["doc_type"].value_counts().to_dict())
        print("forms:", f["form"].value_counts().to_dict())
        n_years = max(1.0, (f["filing_date"].max() - pd.Timestamp(start)).days / 365.25)
        few = per_year["total"][per_year["total"] < 3.5 * n_years]
        if len(few):
            print(f"Suspiciously few filings (< 3.5/yr): {few.to_dict()}")
        absent = [t for t in tickers if t not in per_year.index]
        if absent:
            print(f"No filings at all: {absent}")


if __name__ == "__main__":
    main()
