"""Daily adjusted close prices from Yahoo Finance (yfinance), cached in parquet."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from llmquant.config import ROOT, Config

log = logging.getLogger(__name__)

PRICES_PATH = ROOT / "data" / "prices.parquet"
_YF_CACHE = ROOT / "data" / ".yfinance_cache"


def _download(tickers: list[str], start: str, end: str | None, retries: int = 4) -> pd.DataFrame:
    """Download adjusted closes (wide) for `tickers`, retrying the ones that fail."""
    import yfinance as yf

    # cache sqlite privé pour éviter les erreurs "database is locked" de yfinance
    _YF_CACHE.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(_YF_CACHE))

    frames: list[pd.DataFrame] = []
    todo = list(tickers)
    for attempt in range(retries):
        if not todo:
            break
        raw = yf.download(todo, start=start, end=end, auto_adjust=True, progress=False,
                          threads=False, multi_level_index=True)
        if raw is not None and not raw.empty:
            close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
            if not isinstance(raw.columns, pd.MultiIndex):
                close.columns = todo[:1]
            close = close.dropna(axis=1, how="all")
            frames.append(close)
            todo = [t for t in todo if t not in close.columns]
        if todo:  # on réessaie les tickers manquants avec une attente croissante
            wait = 2 ** (attempt + 1)
            log.warning("yfinance: %d tickers missing (%s), retry in %ds", len(todo), todo, wait)
            time.sleep(wait)
    if todo:
        log.error("yfinance: no data for %s", todo)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1)
    out.index = pd.DatetimeIndex(out.index).tz_localize(None).normalize()
    out.index.name = "date"
    out.columns.name = None
    return out.sort_index()


def load_prices(tickers: list[str], start: str, end: str | None = None,
                refresh: bool = False, path: Path = PRICES_PATH) -> pd.DataFrame:
    """Wide DataFrame of adjusted closes (index `date`, columns = tickers).

    Tickers missing from the parquet cache are downloaded and merged into it;
    `refresh=True` re-downloads all requested tickers.
    """
    cache = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    missing = list(tickers) if refresh else [t for t in tickers if t not in cache.columns]
    if missing:
        log.info("Downloading prices for %d tickers from %s", len(missing), start)
        new = _download(missing, start, None)
        if not new.empty:
            cache = cache.drop(columns=[c for c in new.columns if c in cache.columns])
            cache = new if cache.empty else cache.join(new, how="outer")
            cache = cache.sort_index()
            cache.index.name = "date"
            path.parent.mkdir(parents=True, exist_ok=True)
            cache.to_parquet(path)
    cols = [t for t in tickers if t in cache.columns]
    out = cache.loc[pd.Timestamp(start):(pd.Timestamp(end) if end else None), cols]
    return out.dropna(how="all")


def load_universe_and_benchmarks(cfg: Config, refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prices of the universe and of the benchmark ETFs (SPY, QQQ, RSP)."""
    universe, benchmarks = cfg.universe, list(cfg.benchmarks)
    start = cfg.dates["data_start"]
    allp = load_prices(universe + benchmarks, start, refresh=refresh)
    return allp[[t for t in universe if t in allp]], allp[[t for t in benchmarks if t in allp]]


def trading_calendar(path: Path = PRICES_PATH, ref: str = "SPY") -> pd.DatetimeIndex | None:
    """Trading days from the cached SPY series, or None if no cache."""
    if not path.exists():
        return None
    try:
        px = pd.read_parquet(path, columns=[ref])
    except (KeyError, ValueError):  # pas de colonne SPY dans le cache
        return None
    return pd.DatetimeIndex(px[ref].dropna().index)
