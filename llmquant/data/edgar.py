"""SEC EDGAR: quarterly earnings press releases (8-K item 2.02, exhibit EX-99.1).

Point-in-time rule: `available_date` is the first trading day on which the filing can be
used (acceptance before 09:30 New York time -> same trading day, otherwise next trading day).
Note: `acceptanceDateTime` in the submissions API is UTC (suffix "Z"); it is converted to
New York time here (e.g. JPM 2026-10-13T10:30:38Z is "Accepted 06:30:38" on EDGAR).
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import time as dtime
from pathlib import Path

import pandas as pd
import requests
from bs4 import (
    BeautifulSoup,
    Comment,
    Declaration,
    Doctype,
    NavigableString,
    ProcessingInstruction,
)

from llmquant.config import ROOT, Config
from llmquant.data.prices import trading_calendar

log = logging.getLogger(__name__)

SEC = "https://www.sec.gov"
DATA_SEC = "https://data.sec.gov"
FILINGS_DIR = ROOT / "data" / "filings"
CACHE_DIR = FILINGS_DIR / "_cache"
INDEX_PATH = ROOT / "data" / "filings_index.csv"
MARKET_OPEN = dtime(9, 30)
COLUMNS = ["ticker", "cik", "company_name", "accession", "form", "filing_date",
           "acceptance_datetime", "available_date", "items", "doc_url", "text_path",
           "n_chars", "doc_type"]
DATE_COLUMNS = ["filing_date", "acceptance_datetime", "available_date"]
MIN_RELEASE_CHARS = 2_000  # en dessous ce n'est pas un vrai communiqué (pré-annonce, note d'un paragraphe)
# Former registrants whose filings belong to the same listed company (holding-company
# reorganisations give the issuer a new CIK; company_tickers.json only maps the current one).
PREDECESSOR_CIKS: dict[str, list[str]] = {
    "DIS": ["0001001039"],  # TWDC Enterprises 18 Corp. (old Walt Disney Co), until 2019-03 Fox deal
    "XOM": ["0000034088"],  # Exxon Mobil Corp, before ExxonMobil Holdings Corp (2026-07)
}


# --------------------------------------------------------------------------- HTTP

class SecClient:
    """requests wrapper: SEC User-Agent, global rate limit, retries on 429/5xx."""

    def __init__(self, user_agent: str, max_rps: float = 8.0, retries: int = 5):  # la sec tolère 10 requêtes/s
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.min_interval = 1.0 / max_rps
        self.retries = retries
        self._lock = threading.Lock()
        self._next = 0.0

    def _throttle(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._next - now
            self._next = max(now, self._next) + self.min_interval
        if wait > 0:
            time.sleep(wait)

    def get(self, url: str) -> requests.Response:
        for attempt in range(self.retries):
            self._throttle()
            try:
                r = self.session.get(url, timeout=30)
            except requests.RequestException as e:
                log.warning("GET %s failed (%s), attempt %d", url, e, attempt + 1)
            else:
                if r.status_code == 200:
                    return r
                if r.status_code not in (429, 500, 502, 503, 504):
                    r.raise_for_status()
                log.warning("GET %s -> %d, attempt %d", url, r.status_code, attempt + 1)
            time.sleep(min(60, 2 ** (attempt + 1)))
        raise RuntimeError(f"GET {url} failed after {self.retries} attempts")

    def get_json(self, url: str) -> dict:
        return self.get(url).json()


_clients: dict[str, SecClient] = {}  # un seul client par user agent, partagé entre les threads


def _client(cfg: Config | None) -> SecClient:
    if cfg is None:
        from llmquant.config import load_config
        cfg = load_config()
    ua = cfg.sec["user_agent"]
    if ua not in _clients:
        _clients[ua] = SecClient(ua)
    return _clients[ua]


# --------------------------------------------------------------------------- listing

def sec_tickers(cfg: Config | None = None, refresh: bool = False) -> dict[str, str]:
    """Current tickers of SEC registrants -> 10-digit CIK (SEC company_tickers.json, cached on disk)."""
    path = CACHE_DIR / "company_tickers.json"
    if refresh or not path.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(_client(cfg).get(f"{SEC}/files/company_tickers.json").text)
    table = json.loads(path.read_text())
    out: dict[str, str] = {}
    for row in table.values():  # first row = main listing of the company
        out.setdefault(row["ticker"].upper(), f"{int(row['cik_str']):010d}")
    return out


def get_cik(ticker: str, cfg: Config | None = None) -> str:
    """10-digit CIK for a ticker."""
    wanted = ticker.upper().replace(".", "-")
    cik = sec_tickers(cfg).get(wanted)
    if cik is None:
        raise KeyError(f"Ticker {ticker} not found in SEC company_tickers.json")
    return cik


def _submissions(cik: str, start: pd.Timestamp, end: pd.Timestamp,
                 cfg: Config | None) -> tuple[str, pd.DataFrame]:
    """Company name and all filings (recent block + older pages overlapping [start, end])."""
    client = _client(cfg)
    sub = client.get_json(f"{DATA_SEC}/submissions/CIK{cik}.json")
    frames = [pd.DataFrame(sub["filings"]["recent"])]
    for page in sub["filings"].get("files", []):
        if pd.Timestamp(page["filingTo"]) < start or pd.Timestamp(page["filingFrom"]) > end:
            continue
        cached = CACHE_DIR / page["name"]  # older pages are immutable
        if cached.exists():
            data = json.loads(cached.read_text())
        else:
            data = client.get_json(f"{DATA_SEC}/submissions/{page['name']}")
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps(data))
        frames.append(pd.DataFrame(data))
    df = pd.concat(frames, ignore_index=True).drop_duplicates("accessionNumber")
    return sub["name"], df


def to_new_york(ts: str | pd.Timestamp) -> pd.Timestamp:
    """EDGAR acceptanceDateTime (UTC, ISO 'Z') -> naive New York timestamp."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert("America/New_York").tz_localize(None)


def available_date(acceptance_ny: pd.Timestamp, calendar: pd.DatetimeIndex | None = None) -> pd.Timestamp:
    """First trading day the filing is usable: same day if accepted before 09:30 NY, else next."""
    day = acceptance_ny.normalize()
    cal = pd.DatetimeIndex([]) if calendar is None else pd.DatetimeIndex(calendar).normalize()
    if len(cal) == 0 or day + pd.Timedelta(days=7) > cal[-1]:
        # Beyond the known calendar: fall back to weekdays (holidays not handled).
        tail_start = day - pd.Timedelta(days=7) if len(cal) == 0 else cal[-1] + pd.Timedelta(days=1)
        cal = cal.union(pd.bdate_range(tail_start, day + pd.Timedelta(days=10)))
    same_day = acceptance_ny.time() < MARKET_OPEN
    pos = cal.searchsorted(day, side="left" if same_day else "right")
    return cal[pos]


def list_earnings_filings(ticker: str, start: str, end: str | None, cfg: Config,
                          calendar: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """8-K (and 8-K/A) filings whose items include item 2.02, filed in [start, end]."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()
    cik = get_cik(ticker, cfg)
    name, sub = _submissions(cik, start_ts, end_ts, cfg)
    sub["cik"] = cik
    for old in PREDECESSOR_CIKS.get(ticker, []):  # dépôts faits sous un ancien numéro cik
        _, prev = _submissions(old, start_ts, end_ts, cfg)
        sub = pd.concat([sub, prev.assign(cik=old)], ignore_index=True).drop_duplicates("accessionNumber")
    forms = set(cfg.sec["forms"]) | {f + "/A" for f in cfg.sec["forms"]}
    item = cfg.sec["item"]
    has_item = sub["items"].fillna("").map(lambda s: item in [x.strip() for x in s.split(",")])
    fdate = pd.to_datetime(sub["filingDate"])
    sub = sub[sub["form"].isin(forms) & has_item & (fdate >= start_ts) & (fdate <= end_ts)]
    if calendar is None:
        calendar = trading_calendar()
    out = pd.DataFrame({
        "ticker": ticker,
        "cik": sub["cik"],
        "company_name": name,  # current SEC name, also for predecessor filings
        "accession": sub["accessionNumber"],
        "form": sub["form"],
        "filing_date": pd.to_datetime(sub["filingDate"]),
        "acceptance_datetime": sub["acceptanceDateTime"].map(to_new_york),
        "items": sub["items"],
        "primary_doc": sub["primaryDocument"],
    })
    out["available_date"] = out["acceptance_datetime"].map(lambda t: available_date(t, calendar))
    return out.sort_values("acceptance_datetime").reset_index(drop=True)


# --------------------------------------------------------------------------- documents

def parse_filing_index(html: str) -> list[dict]:
    """Documents listed in an EDGAR `-index.htm` page: [{type, url, description, name}]."""
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", class_="tableFile", summary="Document Format Files") \
        or soup.find("table", class_="tableFile")
    docs = []
    for tr in table.find_all("tr") if table else []:
        tds = tr.find_all("td")
        a = tr.find("a")
        if len(tds) < 4 or a is None:
            continue
        href = a["href"].replace("/ix?doc=", "")
        docs.append({"type": tds[3].get_text(strip=True), "description": tds[1].get_text(" ", strip=True),
                     "name": a.get_text(strip=True), "url": SEC + href if href.startswith("/") else href})
    return docs


def _is_text_doc(name: str) -> bool:
    return name.lower().endswith((".htm", ".html", ".txt"))


def select_exhibit(docs: list[dict], form: str = "8-K") -> dict | None:
    """Pick the press release: EX-99.1, else a doc described as a press release (exhibits are
    sometimes mislabelled, e.g. NVDA EX-95.1), else first EX-99*, else the primary document."""
    docs = [d for d in docs if _is_text_doc(d["name"]) and "complete submission" not in d["description"].lower()]
    norm = [re.sub(r"\s+", "", d["type"].upper()) for d in docs]
    for i, t in enumerate(norm):  # EX-99.1, EX-99.01, EX-99.(1)
        if re.fullmatch(r"EX-99\.?\(?0*1\)?", t):
            return docs[i]
    for d in docs:
        if re.search(r"(press|news|earnings) release", d["description"], re.I):
            return d
    for i, t in enumerate(norm):
        if t.startswith("EX-99"):
            return docs[i]
    for i, t in enumerate(norm):
        if t == form.upper() or t.startswith("8-K"):
            return docs[i]
    return docs[0] if docs else None


_UNIT_CELLS = {")", "%", ")%", "%)", "pts", "bps"}  # cellules recollées à la précédente, ex 12 | %
_BULLETS = {"•", "·", "●", "○", "▪", "■", "◦", "-", "–", "—", "*"}
_SGML = r"</?(?:DOCUMENT|TEXT)>|<(?:TYPE|SEQUENCE|FILENAME|DESCRIPTION)>[^<\n]*"


def strip_sgml(raw: str | bytes) -> str | bytes:
    """Remove the EDGAR SGML wrapper (<DOCUMENT><TYPE>EX-99.1<SEQUENCE>2...) around a document."""
    if isinstance(raw, bytes):
        return re.sub(_SGML.encode(), b"", raw, flags=re.I)
    return re.sub(_SGML, "", raw, flags=re.I)


def _table_to_text(table) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells: list[str] = []
        for td in tr.find_all(["td", "th"]):
            c = re.sub(r"\s+", " ", td.get_text(" ", strip=True)).strip()
            if not c or c == "$":
                continue
            if c in _UNIT_CELLS and cells:
                cells[-1] += c
            elif cells and cells[-1] in _BULLETS:
                cells[-1] += " " + c
            else:
                cells.append(c)
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


_BLOCKS = ["p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "table", "center", "pre"]


def html_to_text(html: str | bytes) -> str:
    """Clean text from an EDGAR HTML document; tables become `cell | cell` rows."""
    soup = BeautifulSoup(strip_sgml(html), "lxml")
    for tag in soup(["script", "style", "head", "title", "ix:header"]):
        tag.decompose()
    for node in soup.find_all(string=lambda x: isinstance(x, (Comment, Declaration, Doctype, ProcessingInstruction))):
        node.extract()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        tag.decompose()
    for s in soup.find_all(string=True):  # source line breaks are just whitespace in HTML
        if s.find_parent("pre") is None and re.search(r"\s", s):
            s.replace_with(re.sub(r"\s+", " ", s))
    for table in soup.find_all("table"):
        if table.find_parent("table") is None:
            table.replace_with(NavigableString("\n" + _table_to_text(table) + "\n"))
    for tag in soup.find_all(_BLOCKS):
        tag.insert_after(NavigableString("\n"))
    return clean_text(soup.get_text(""))


def clean_text(text: str) -> str:
    """Collapse whitespace within lines and drop empty lines."""
    text = text.replace("\xa0", " ").replace("​", "").replace("\r", "\n")
    lines = (re.sub(r"[ \t\f\v]+", " ", ln).strip() for ln in text.split("\n"))
    return "\n".join(ln for ln in lines if ln)


def _download_text(row: pd.Series, cfg: Config) -> dict:
    """Fetch the filing index, select the press release and save its clean text."""
    client = _client(cfg)
    acc = row["accession"]
    base = f"{SEC}/Archives/edgar/data/{int(row['cik'])}/{acc.replace('-', '')}"
    docs = parse_filing_index(client.get(f"{base}/{acc}-index.htm").text)
    doc = select_exhibit(docs, row["form"])
    if doc is None:  # index unparsable: fall back to the primary document
        doc = {"url": f"{base}/{row['primary_doc']}", "type": row["form"], "name": row["primary_doc"]}
    r = client.get(doc["url"])
    text = clean_text(strip_sgml(r.text)) if doc["name"].lower().endswith(".txt") else html_to_text(r.content)
    if len(text) < 200:
        raise ValueError(f"text too short ({len(text)} chars) in {doc['url']}")
    rel = Path("data") / "filings" / row["ticker"] / f"{acc}.txt"
    (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / rel).write_text(text, encoding="utf-8")
    return {"doc_url": doc["url"], "doc_type": doc["type"], "text_path": str(rel), "n_chars": len(text)}


def read_index(path: Path = INDEX_PATH) -> pd.DataFrame:
    """Persisted filings index with proper dtypes (empty frame if absent)."""
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype={"cik": str, "accession": str, "items": str}, parse_dates=DATE_COLUMNS)


def fetch_earnings_filings(tickers: list[str], start: str, end: str | None, cfg: Config,
                           refresh: bool = False, workers: int = 4,
                           windows: dict[str, tuple] | None = None) -> pd.DataFrame:
    """List and download earnings press releases; incremental via `data/filings_index.csv`.

    ``windows`` (optional): per ticker (start, end) narrowing [start, end], e.g. the period a
    company belongs to the index (``Universe.windows``).
    """
    index = read_index()
    done = {} if refresh else {r.accession: r for r in index.itertuples(index=False)
                               if isinstance(r.text_path, str) and (ROOT / r.text_path).exists()}
    calendar = trading_calendar()
    if calendar is None:
        log.warning("No cached SPY prices: available_date uses weekdays (no holidays)")
    for n, ticker in enumerate(tickers, 1):
        t_start, t_end = start, end
        if windows and ticker in windows:  # seulement pendant que l'entreprise est dans l'indice
            w_start, w_end = windows[ticker]
            t_start = str(max(pd.Timestamp(start), pd.Timestamp(w_start)).date())
            if w_end is not None:
                t_end = str((min(pd.Timestamp(end), pd.Timestamp(w_end)) if end else pd.Timestamp(w_end)).date())
            if pd.Timestamp(t_start) > (pd.Timestamp(t_end) if t_end else pd.Timestamp.today()):
                continue
        try:
            listed = list_earnings_filings(ticker, t_start, t_end, cfg, calendar)
        except Exception as e:  # noqa: BLE001 - one bad ticker must not stop the run
            log.error("%s: listing failed: %s", ticker, e)
            continue
        todo = [row for _, row in listed.iterrows() if row["accession"] not in done]
        log.info("[%d/%d] %s: %d filings with item %s, %d to download",
                 n, len(tickers), ticker, len(listed), cfg.sec["item"], len(todo))

        def work(row: pd.Series) -> dict | None:
            try:
                return {**row.drop("primary_doc").to_dict(), **_download_text(row, cfg)}
            except Exception as e:  # noqa: BLE001
                log.error("%s %s: download failed: %s", ticker, row["accession"], e)
                return None

        with ThreadPoolExecutor(workers) as pool:
            new = [r for r in pool.map(work, todo) if r is not None]
        if new:
            index = index[~index["accession"].isin([r["accession"] for r in new])]
            index = pd.concat([index, pd.DataFrame(new)], ignore_index=True)
            index = index[COLUMNS].sort_values(["ticker", "acceptance_datetime"])
            INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
            index.to_csv(INDEX_PATH, index=False)
            done.update({r["accession"]: r for r in new})

    out = read_index()
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.max
    mask = out["ticker"].isin(tickers) & out["filing_date"].between(pd.Timestamp(start), end_ts)
    return out[mask].reset_index(drop=True)



def earnings_releases(cfg: Config) -> pd.DataFrame:
    """Downloaded filings of the active universe, restricted to real press releases."""
    idx = read_index()
    if idx.empty:
        return idx
    keep = idx["n_chars"].fillna(0) >= MIN_RELEASE_CHARS
    if (~keep).any():
        log.info("ignoring %d short 8-K 2.02 exhibits (< %d chars)", int((~keep).sum()), MIN_RELEASE_CHARS)
    return idx[keep & idx["ticker"].isin(cfg.universe)].reset_index(drop=True)
