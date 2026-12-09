"""Investment universes defined by an index, point in time.

An index universe (S&P 500, Nasdaq-100) is stored as membership intervals in
``data/universe/<name>.csv`` (built by ``scripts/1_build_universe.py``)::

    ticker, symbol, start, end, status

* ``ticker``: the Yahoo Finance / SEC ticker used everywhere in the project
  (current symbol of the company: Facebook's ``FB`` membership is stored under ``META``);
* ``symbol``: the symbol the index used at that time;
* ``[start, end)``: the stock is a member from ``start`` (included) to ``end``
  (excluded); an empty ``end`` means it is still a member;
* ``status``: ``ok`` if prices exist, ``delisted`` if the company no longer trades
  (acquired, bankrupt). Yahoo Finance keeps no history for delisted stocks, so these
  members cannot be traded in the backtest: that is the remaining survivorship bias,
  measured by comparing our equal-weight universe with the equal-weight ETF (RSP, QQEW).

A fixed list (``tickers:`` in ``config.yaml``) is a universe whose members never change.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

from llmquant.config import ROOT, Config

log = logging.getLogger(__name__)

UNIVERSE_DIR = ROOT / "data" / "universe"
COLUMNS = ["ticker", "symbol", "start", "end", "status"]

# Old index symbol -> current ticker of the same listed company (ticker changes and
# renames, 2017-2026). Without this, Yahoo Finance has no prices for the old symbol.
RENAMES: dict[str, str] = {
    "ABC": "COR",      # AmerisourceBergen -> Cencora (2023)
    "ANTM": "ELV",     # Anthem -> Elevance Health (2022)
    "ARNC": "HWM",     # Arconic Inc. -> Howmet Aerospace (2020)
    "BHGE": "BKR",     # Baker Hughes, a GE company -> Baker Hughes (2019)
    "BK": "BNY",       # Bank of New York Mellon -> BNY (2026)
    "BLL": "BALL",     # Ball Corp (2022)
    "CTL": "LUMN",     # CenturyLink -> Lumen (2020)
    "CTRP": "TCOM",    # Ctrip -> Trip.com (2019)
    "DWDP": "DD",      # DowDuPont -> DuPont (2019)
    "EQR": "VMRK",     # Equity Residential -> Vivmark Residential (2026, same CIK 906107)
    "FB": "META",      # Facebook -> Meta Platforms (2022)
    "FBHS": "FBIN",    # Fortune Brands Home & Security -> Fortune Brands Innovations (2022)
    "FI": "FISV",      # Fiserv back to FISV (2025)
    "FLT": "CPAY",     # FleetCor -> Corpay (2024)
    "GPS": "GAP",      # Gap Inc. (2024)
    "HCP": "DOC",      # HCP -> Healthpeak (PEAK, 2019) -> DOC (2024)
    "PEAK": "DOC",
    "HFC": "DINO",     # HollyFrontier -> HF Sinclair (2022)
    "HRS": "LHX",      # Harris -> L3Harris (2019)
    "JEC": "J",        # Jacobs Engineering -> Jacobs Solutions (2019)
    "KORS": "CPRI",    # Michael Kors -> Capri Holdings (2019)
    "MMC": "MRSH",     # Marsh & McLennan -> Marsh McLennan (2026)
    "MYL": "VTRS",     # Mylan -> Viatris (2020)
    "NLOK": "GEN",     # Symantec -> NortonLifeLock -> Gen Digital (2022)
    "SYMC": "GEN",
    "PSKY": "SKYD",    # Paramount Skydance -> Skydance (2026, same CIK 2041610)
    "PCLN": "BKNG",    # Priceline -> Booking Holdings (2018)
    "PKI": "RVTY",     # PerkinElmer -> Revvity (2023)
    "RE": "EG",        # Everest Re -> Everest Group (2023)
    "UTX": "RTX",      # United Technologies -> Raytheon Technologies / RTX (2020)
    "WLTW": "WTW",     # Willis Towers Watson (2022)
}

# Several share classes of one company: keep one line per company (same press releases).
SHARE_CLASSES: dict[str, str] = {
    "GOOG": "GOOGL", "FOX": "FOXA", "NWS": "NWSA", "UA": "UAA",
    "DISCK": "DISCA", "LBTYK": "LBTYA", "LILAK": "LILA", "BF.B": "BF-B", "BRK.B": "BRK-B",
}


def yahoo_ticker(symbol: str) -> str:
    """Index symbol -> project ticker (current Yahoo Finance symbol of the same company)."""
    s = str(symbol).strip().upper()
    s = SHARE_CLASSES.get(s, s)
    s = RENAMES.get(s, s)
    return s.replace(".", "-")


@dataclass(frozen=True)
class Universe:
    name: str
    label: str
    membership: pd.DataFrame = field(repr=False)  # ticker, start, end (NaT = still a member), status
    benchmarks: dict[str, str] = field(default_factory=dict)

    @property
    def tickers(self) -> list[str]:
        """Every tradable ticker that was a member at some point (prices available)."""
        m = self.membership
        return sorted(m.loc[m["status"] == "ok", "ticker"].unique())

    @property
    def is_fixed(self) -> bool:
        # liste fixe = tout le monde membre depuis toujours, sans date de sortie
        return bool(self.membership["end"].isna().all() and (self.membership["start"] <= pd.Timestamp("1990-01-01")).all())

    def members(self, date: str | pd.Timestamp, tradable_only: bool = True) -> set[str]:
        """Tickers in the index at the close of ``date``."""
        d = pd.Timestamp(date)
        m = self.membership
        live = (m["start"] <= d) & (m["end"].isna() | (m["end"] > d))
        if tradable_only:
            live &= m["status"] == "ok"
        return set(m.loc[live, "ticker"])

    def windows(self, margin_days: int = 180) -> dict[str, tuple[pd.Timestamp, pd.Timestamp | None]]:
        """Per tradable ticker: (first start - margin, last end) of its membership.

        Press releases outside this window are never used (a text score stays valid
        ``text_max_age_days`` after publication, well under the margin).
        """
        m = self.membership[self.membership["status"] == "ok"]
        out = {}
        for t, g in m.groupby("ticker"):  # un ticker peut entrer et sortir plusieurs fois
            end = None if g["end"].isna().any() else g["end"].max()
            out[t] = (g["start"].min() - pd.Timedelta(days=margin_days), end)
        return out

    def coverage(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        """Per date: number of index members and how many of them can be traded."""
        rows = []
        for d in dates:
            n_all = len(self.members(d, tradable_only=False))
            n_ok = len(self.members(d))
            rows.append({"date": d, "membres": n_all, "avec cours": n_ok,
                         "couverture": n_ok / n_all if n_all else float("nan")})
        return pd.DataFrame(rows).set_index("date")


def fixed_universe(name: str, label: str, tickers: list[str], benchmarks: dict[str, str]) -> Universe:
    m = pd.DataFrame({"ticker": list(tickers), "symbol": list(tickers),
                      "start": pd.Timestamp("1900-01-01"), "end": pd.NaT, "status": "ok"})
    return Universe(name, label, m, dict(benchmarks))


@lru_cache(maxsize=16)
def _read_membership(path: str, mtime: float) -> pd.DataFrame:
    # mtime sert de clé de cache, un fichier modifié est relu
    df = pd.read_csv(path, dtype={"ticker": str, "symbol": str, "status": str}, parse_dates=["start", "end"],
                     keep_default_na=False, na_values={"end": [""], "start": [""]})
    return df[COLUMNS]


def load_universe(cfg: Config, name: str | None = None) -> Universe:
    """Universe ``name`` (default: the active one, ``cfg.universe_name``)."""
    name = name or cfg.universe_name
    spec = cfg.universe_spec(name)
    label = spec.get("label", name)
    bench = dict(spec.get("benchmarks") or {})
    if "tickers" in spec:
        return fixed_universe(name, label, list(spec["tickers"]), bench)
    path = ROOT / spec["membership"]
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `uv run python scripts/1_build_universe.py`")
    return Universe(name, label, _read_membership(str(path), path.stat().st_mtime).copy(), bench)


def intervals_from_snapshots(snapshots: list[tuple[pd.Timestamp, set[str]]],
                             end_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Membership intervals (symbol, start, end) from dated full snapshots of the index.

    ``snapshots`` = [(date, set of symbols)] sorted by date; each snapshot holds until the next
    one. A symbol present in the last snapshot has no end date.
    """
    rows = []
    open_since: dict[str, pd.Timestamp] = {}
    for date, members in snapshots:
        for s in list(open_since):
            if s not in members:
                rows.append((s, open_since.pop(s), date))
        for s in members:
            open_since.setdefault(s, date)
    for s, start in open_since.items():
        rows.append((s, start, end_date if end_date is not None else pd.NaT))
    return pd.DataFrame(rows, columns=["symbol", "start", "end"]).sort_values(["symbol", "start"]).reset_index(drop=True)


def to_project_tickers(intervals: pd.DataFrame, tradable: set[str]) -> pd.DataFrame:
    """Map index symbols to project tickers, merge share classes / renamed symbols, set ``status``.

    Overlapping or touching intervals of the same ticker (FB then META, GOOG and GOOGL) are merged.
    """
    df = intervals.copy()
    df["ticker"] = df["symbol"].map(yahoo_ticker)
    rows = []
    for ticker, g in df.sort_values("start").groupby("ticker"):
        cur = None
        for r in g.itertuples(index=False):  # fusion des intervalles qui se touchent
            end = r.end if pd.notna(r.end) else pd.Timestamp.max
            if cur and r.start <= cur[2]:
                cur[2] = max(cur[2], end)
                cur[3].add(r.symbol)
            else:
                if cur:
                    rows.append(cur)
                cur = [ticker, r.start, end, {r.symbol}]
        rows.append(cur)
    out = pd.DataFrame([{"ticker": t, "symbol": "/".join(sorted(s)), "start": a,
                         "end": (pd.NaT if b == pd.Timestamp.max else b)} for t, a, b, s in rows])
    out["status"] = ["ok" if t in tradable else "delisted" for t in out["ticker"]]
    return out[COLUMNS].sort_values(["ticker", "start"]).reset_index(drop=True)
