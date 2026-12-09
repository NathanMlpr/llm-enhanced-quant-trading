"""Build the point-in-time compositions of the S&P 500 and the Nasdaq-100 (data/universe/*.csv).

Sources (pinned versions, downloaded to data/universe/raw/):
* S&P 500: daily historical components since 1996, github.com/fja05680/sp500 (from
  Andreas Clenow's "Trading Evolved" list, updated from Wikipedia), completed with the
  current list of the Wikipedia page "List of S&P 500 companies" for the last changes.
* Nasdaq-100: yearly lists and dated changes, github.com/jmccarrell/n100tickers
  (follows the Nasdaq index announcements).

A member is tradable (``status = ok``) when Yahoo Finance has its prices; companies that
no longer trade (acquired, bankrupt) are kept with ``status = delisted`` for the coverage
statistics. Prices are downloaded on the way (data/prices.parquet).

Usage: uv run python scripts/1_build_universe.py [--universe sp500 ndx] [--offline]
"""
from __future__ import annotations

import argparse
import io
import logging
from datetime import date

import pandas as pd
import requests
import yaml

from llmquant.config import load_config
from llmquant.data.edgar import sec_tickers
from llmquant.data.prices import PRICES_PATH, load_prices
from llmquant.data.universe import (
    UNIVERSE_DIR,
    Universe,
    intervals_from_snapshots,
    to_project_tickers,
)

log = logging.getLogger("build_universe")

RAW = UNIVERSE_DIR / "raw"
SP500_SHA = "a2430f2af0c79ddf0748e91de11bdeb1616ab5a7"  # fja05680/sp500, 2026-09-07 update
SP500_URL = (f"https://raw.githubusercontent.com/fja05680/sp500/{SP500_SHA}/"
             "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")
WIKI_OLDID = 1384572480  # revision of "List of S&P 500 companies" used for changes after the CSV
WIKI_URL = f"https://en.wikipedia.org/w/index.php?title=List_of_S%26P_500_companies&oldid={WIKI_OLDID}"
NDX_SHA = "4ce85254b67f27540abedbb93a109687eafe39f0"  # jmccarrell/n100tickers, 2026-11-20
NDX_URL = ("https://raw.githubusercontent.com/jmccarrell/n100tickers/{sha}/src/nasdaq_100_ticker_history/"
           "n100-ticker-changes-{year}.yaml")
HISTORY_START = pd.Timestamp("2017-01-01")  # membership needed from data_start (2018) minus a margin
USER_AGENT = "llmquant-research/0.1 (university project)"


def _get(url: str, path, offline: bool) -> bytes:
    # chaque source est gardée dans data/universe/raw, on ne la télécharge qu'une fois
    if path.exists() and (offline or path.stat().st_size > 0):
        return path.read_bytes()
    if offline:
        raise FileNotFoundError(path)
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
    r.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    return r.content


def sp500_snapshots(offline: bool) -> list[tuple[pd.Timestamp, set[str]]]:
    hist = pd.read_csv(io.BytesIO(_get(SP500_URL, RAW / f"sp500_components_{SP500_SHA[:7]}.csv", offline)))
    hist["date"] = pd.to_datetime(hist["date"])
    hist = hist.sort_values("date")
    before = hist[hist["date"] <= HISTORY_START].tail(1).assign(date=HISTORY_START)  # composition au départ
    hist = pd.concat([before, hist[hist["date"] > HISTORY_START]])
    snaps = [(d, set(t.split(","))) for d, t in zip(hist["date"], hist["tickers"])]

    # Changes after the last row of the CSV: current Wikipedia list. Additions take their
    # "Date added"; removals (no date on the page) are dated with the first later addition.
    html = _get(WIKI_URL, RAW / f"sp500_wikipedia_{WIKI_OLDID}.html", offline).decode("utf-8")
    current = pd.read_html(io.StringIO(html))[0]
    current["Date added"] = pd.to_datetime(current["Date added"], errors="coerce")
    last_date, last = snaps[-1]
    now = set(current["Symbol"])
    added = current[~current["Symbol"].isin(last)].copy()
    removed = last - now
    log.info("S&P 500 after %s: +%s -%s", last_date.date(), sorted(added["Symbol"]), sorted(removed))
    added["when"] = added["Date added"].where(added["Date added"] > last_date, last_date + pd.Timedelta(days=1))
    members = set(last)
    for i, (d, g) in enumerate(added.sort_values("when").groupby("when")):
        members = (members | set(g["Symbol"])) - (removed if i == 0 else set())
        snaps.append((pd.Timestamp(d), set(members)))
    if added.empty and removed:
        snaps.append((last_date + pd.Timedelta(days=1), members - removed))
    return snaps


def ndx_snapshots(offline: bool, last_year: int) -> list[tuple[pd.Timestamp, set[str]]]:
    snaps = []
    for year in range(HISTORY_START.year, last_year + 1):
        raw = _get(NDX_URL.format(sha=NDX_SHA, year=year), RAW / f"ndx_{year}_{NDX_SHA[:7]}.yaml", offline)
        doc = yaml.load(raw.decode("utf-8"), Loader=yaml.BaseLoader)  # BaseLoader: "ON" stays a ticker
        members = set(doc["tickers_on_Jan_1"])
        snaps.append((pd.Timestamp(year, 1, 1), set(members)))
        for d in sorted(doc.get("changes") or {}):
            ops = doc["changes"][d]
            members = (members | set(ops.get("union") or [])) - set(ops.get("difference") or [])
            snaps.append((pd.Timestamp(d), set(members)))
    return snaps


def build(name: str, snaps: list[tuple[pd.Timestamp, set[str]]], cfg, offline: bool) -> pd.DataFrame:
    intervals = intervals_from_snapshots(snaps)
    mapped = to_project_tickers(intervals, tradable=set())
    # Only companies listed today can have prices on Yahoo Finance. The symbol of a delisted
    # company is sometimes reused by another security: never download those.
    listed = set(sec_tickers(cfg, refresh=not offline))
    candidates = sorted(t for t in mapped["ticker"].unique() if t in listed)
    if offline:
        prices = pd.read_parquet(PRICES_PATH)
    else:
        prices = load_prices(candidates, cfg.dates["data_start"])
    have = {t for t in candidates if t in prices.columns and prices[t].notna().sum() >= 20}
    out = to_project_tickers(intervals, tradable=have)
    path = UNIVERSE_DIR / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.assign(start=out["start"].dt.date, end=out["end"].dt.date).to_csv(path, index=False)
    return out


def report(name: str, out: pd.DataFrame, cfg) -> None:
    u = Universe(name, name, out)
    dates = pd.date_range(cfg.dates["backtest_start"], pd.Timestamp.today(), freq="YS")
    print(f"\n== {name}: {out['ticker'].nunique()} companies, "
          f"{(out['status'] == 'ok').groupby(out['ticker']).any().sum()} with prices")
    print(u.coverage(dates).to_string(float_format="{:.1%}".format))
    gone = out[out["status"] == "delisted"].sort_values("end")
    print(f"no prices (delisted): {len(gone)} -> " + ", ".join(f"{r.symbol}({str(r.end)[:7]})" for r in gone.itertuples()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--universe", nargs="*", default=["sp500", "ndx"], choices=["sp500", "ndx"])
    p.add_argument("--offline", action="store_true", help="use data/universe/raw and the price cache only")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    cfg = load_config()
    for name in args.universe:
        snaps = sp500_snapshots(args.offline) if name == "sp500" else ndx_snapshots(args.offline, date.today().year)
        out = build(name, snaps, cfg, args.offline)
        report(name, out, cfg)
        bench = list(cfg.universe_spec(name).get("benchmarks") or {})
        if not args.offline:
            load_prices(bench, cfg.dates["data_start"])


if __name__ == "__main__":
    main()
