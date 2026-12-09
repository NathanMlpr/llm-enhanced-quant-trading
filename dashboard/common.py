"""Shared helpers of the dashboard: cached loaders, strategy colours, formatting, Plotly layout.

Loaders are keyed on file modification times, so a new run of ``scripts/4_run_backtest.py``
(or new LLM scores) shows up on the next interaction without restarting the server.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # pour importer llmquant quand streamlit lance dashboard/app.py
    sys.path.insert(0, str(ROOT))

from llmquant.config import load_config
from llmquant.strategy.backtest import slugify

BACKTEST_DIR = ROOT / "outputs" / "backtest"
WEIGHTS_DIR = ROOT / "outputs" / "weights"
DATA_DIR = ROOT / "data"
PRICES_PATH = DATA_DIR / "prices.parquet"
FILINGS_INDEX = DATA_DIR / "filings_index.csv"

CMD_BACKTEST = "uv run python scripts/4_run_backtest.py --universe sp500 ndx top30"
CMD_FETCH = "uv run python scripts/2_fetch_data.py"
CMD_SCORE = "uv run python scripts/3_score_filings.py"

A_NAME = "A - Momentum"
EW_NAME = "Univers équipondéré"


def llm_label() -> str:
    return f"LLM ({config().llm['model']})"


# ---------------------------------------------------------------- files & caching

def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except FileNotFoundError:
        return None


def _nonempty(path: Path) -> bool:
    try:
        return path.stat().st_size > 0
    except FileNotFoundError:
        return False


# les fonctions en cache prennent la date de modification du fichier, un fichier modifié est relu
@st.cache_data(show_spinner=False)
def _config(mtime_key: float | None, universe_name: str | None = None):
    return load_config(universe=universe_name)


def universe() -> str:
    """Universe chosen in the sidebar (default: the active one of config.yaml)."""
    base = _config(_mtime(ROOT / "config.yaml"))
    choice = st.session_state.get("universe")
    return choice if choice in base.universe_names else base.universe_name


def universe_names() -> list[str]:
    return _config(_mtime(ROOT / "config.yaml")).universe_names


def universe_label(name: str | None = None) -> str:
    base = _config(_mtime(ROOT / "config.yaml"))
    return base.universe_spec(name or universe()).get("label", name or universe())


def config():
    return _config(_mtime(ROOT / "config.yaml"), universe())


def market() -> str:
    """The index ETF of the universe (SPY, QQQ): reference for alpha and abnormal returns."""
    return next(iter(config().benchmarks), "SPY")


def backtest_dir() -> Path:
    return BACKTEST_DIR / universe()


def weights_dir() -> Path:
    return WEIGHTS_DIR / universe()


@st.cache_data(show_spinner=False)
def _read_parquet(path: str, mtime_key: float | None) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime_key: float | None) -> pd.DataFrame:
    return pd.read_csv(path)


def read_parquet(path: Path) -> pd.DataFrame | None:
    if not _nonempty(path):
        return None
    return _read_parquet(str(path), _mtime(path))


def read_csv(path: Path) -> pd.DataFrame | None:
    if not _nonempty(path):
        return None
    df = _read_csv(str(path), _mtime(path))
    return None if df.empty else df


def missing(what: str, command: str) -> None:
    st.info(f"{what} : lancer `{command}`")


def returns() -> pd.DataFrame | None:
    df = read_parquet(backtest_dir() / "returns.parquet")
    if df is None:
        return None
    df = df.copy()
    df.index = pd.DatetimeIndex(df.index).astype("datetime64[ns]")
    return df


def _score_mtimes() -> tuple:
    return (_mtime(DATA_DIR / "scores_llm.csv"), _mtime(FILINGS_INDEX))


@st.cache_data(show_spinner=False)
def _scores(key: tuple, universe_name: str) -> pd.DataFrame:
    from llmquant.text.scoring import load_scores

    try:
        return load_scores(load_config(universe=universe_name))
    except Exception:  # noqa: BLE001 - missing index / malformed cache: no scores
        return pd.DataFrame()


def scores() -> pd.DataFrame:
    """LLM scores of the selected universe (empty if none)."""
    return _scores(_score_mtimes(), universe())


@st.cache_data(show_spinner=False)
def _releases(key: float | None, universe_name: str) -> pd.DataFrame:
    from llmquant.data.edgar import earnings_releases

    try:
        df = earnings_releases(load_config(universe=universe_name))
    except Exception:  # noqa: BLE001
        return pd.DataFrame()
    for c in ("filing_date", "acceptance_datetime", "available_date"):
        if c in df:
            df[c] = pd.to_datetime(df[c])
    return df


def releases() -> pd.DataFrame:
    return _releases(_mtime(FILINGS_INDEX), universe())


@st.cache_data(show_spinner=False)
def _prices(key: float | None, universe_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    from llmquant.data.prices import load_universe_and_benchmarks

    return load_universe_and_benchmarks(load_config(universe=universe_name))


def prices() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Universe and benchmark prices from the local cache only (never downloads)."""
    if not PRICES_PATH.exists():
        return None
    return _prices(_mtime(PRICES_PATH), universe())


@st.cache_data(show_spinner=False)
def _universe_obj(key: float | None, universe_name: str):
    from llmquant.data.universe import load_universe

    return load_universe(load_config(universe=universe_name))


def universe_obj():
    """Membership of the selected universe (``llmquant.data.universe.Universe``)."""
    spec = config().universe_spec()
    path = ROOT / spec["membership"] if "membership" in spec else ROOT / "config.yaml"
    return _universe_obj(_mtime(path), universe())


def latest_weights() -> tuple[pd.DataFrame | None, dict]:
    df = read_csv(weights_dir() / "latest.csv")
    meta_path = weights_dir() / "latest.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if _nonempty(meta_path) else {}
    return df, meta


def weight_files() -> dict[str, Path]:
    """Display name -> weights parquet, ordered like the returns columns."""
    files = {p.stem.removeprefix("weights_"): p for p in sorted(backtest_dir().glob("weights_*.parquet"))}
    rets = returns()
    names = list(rets.columns) if rets is not None else []
    out = {n: files.pop(slugify(n)) for n in names if slugify(n) in files}
    out.update({slug: p for slug, p in files.items()})
    return out


# ---------------------------------------------------------------- sidebar state

def strategy_names() -> dict[str, str]:
    """Roles -> series names: A, B, C."""
    return {"A": A_NAME, "B": "B - LLM", "C": "C - Hybride LLM"}


def order_series(names) -> list[str]:
    def key(n: str) -> tuple:
        fam = {"A": 0, "C": 1, "B": 2}.get(n[:1], 9) if " - " in n else 9
        bench = ["Univers équipondéré", "SPY", "QQQ", "RSP", "QQEW"]
        return (fam, bench.index(n) if n in bench else 0, n)

    return sorted(names, key=key)


# ---------------------------------------------------------------- colours

def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:  # noqa: BLE001
        return False


# Validated reference palette (dataviz skill): only the first three slots are used together
# for A / B / C; benchmarks stay neutral gray and are told apart by dash pattern + legend.
PALETTE = {
    "light": {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
              "magenta": "#e87ba4", "green": "#008300", "violet": "#6250d6", "red": "#e34948",
              "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9",
              "neutral": "#f0efec"},
    "dark": {"blue": "#3987e5", "orange": "#d95926", "aqua": "#199e70", "yellow": "#c98500",
             "magenta": "#d55181", "green": "#0ca30c", "violet": "#9085e9", "red": "#e66767",
             "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a",
             "neutral": "#383835"},
}
CATEGORICAL = ["blue", "orange", "aqua", "yellow", "magenta", "green", "violet", "red"]


def pal() -> dict[str, str]:
    return PALETTE["dark" if is_dark() else "light"]


BENCH_DASH = {"SPY": "solid", "QQQ": "dash", "RSP": "dot", "QQEW": "dot", EW_NAME: "longdash"}


def series_style(name: str) -> dict:
    """Line style per series: hue = family (A / B / C), benchmarks in gray."""
    p = pal()
    if name in BENCH_DASH:
        return {"color": p["ink2"] if name == market() else p["muted"], "dash": BENCH_DASH[name], "width": 1.6}
    fam = name[:1]
    color = {"A": p["blue"], "B": p["aqua"], "C": p["orange"]}.get(fam, p["violet"])
    return {"color": color, "dash": "solid", "width": 2.4}


def diverging_scale() -> list:
    """Score colour scale on [-1, 1]: red (negative) -> neutral gray -> blue (positive)."""
    p = pal()
    return [[0.0, p["red"]], [0.5, p["neutral"]], [1.0, p["blue"]]]


def sequential_scale() -> list:
    if is_dark():
        return [[0.0, "#104281"], [0.5, "#3987e5"], [1.0, "#cde2fb"]]
    return [[0.0, "#cde2fb"], [0.5, "#3987e5"], [1.0, "#0d366b"]]


def quintile_colors() -> dict[int, str]:
    p = pal()
    light_red, light_blue = ("#f0a3a2", "#86b6ef") if not is_dark() else ("#9e3a3a", "#256abf")
    return {1: p["red"], 2: light_red, 3: p["muted"], 4: light_blue, 5: p["blue"]}


# ---------------------------------------------------------------- formatting

def fr_num(x: float, digits: int = 2, signed: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    s = f"{x:+,.{digits}f}" if signed else f"{x:,.{digits}f}"
    return s.replace(",", " ").replace(".", ",")


def fr_pct(x: float, digits: int = 1, signed: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    return fr_num(100 * x, digits, signed) + " %"


def fr_date(t) -> str:
    return pd.Timestamp(t).strftime("%d/%m/%Y")


def layout(fig: go.Figure, *, height: int = 420, ytitle: str | None = None, yfmt: str | None = None,
           log: bool = False, legend: bool = True, hover: str = "x unified") -> go.Figure:
    p = pal()
    fig.update_layout(
        height=height, separators=", ", hovermode=hover,
        margin=dict(l=8, r=8, t=36 if legend else 12, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title=None),
        showlegend=legend,
    )
    fig.update_xaxes(showgrid=False, hoverformat="%d/%m/%Y", linecolor=p["muted"])
    fig.update_yaxes(title=ytitle, tickformat=yfmt, gridcolor=p["grid"], zeroline=False)
    if log:
        fig.update_yaxes(type="log")
    return fig


def add_period_marks(fig: go.Figure, start: pd.Timestamp, end: pd.Timestamp) -> None:
    """Vertical marks at the start of the out-of-sample window and of the post-cutoff window."""
    cfg = config()
    p = pal()
    marks = {"Hors échantillon": pd.Timestamp(cfg.dates["oos_start"])}
    cutoff = cfg.llm.get("knowledge_cutoff")
    if cutoff:
        marks["Coupure LLM"] = pd.Timestamp(cutoff).normalize() + pd.offsets.MonthBegin(1)
    for label, t in marks.items():
        if start < t < end:
            fig.add_vline(x=t, line=dict(color=p["muted"], width=1, dash="dot"))
            fig.add_annotation(x=t, y=1, yref="paper", text=label, showarrow=False, xanchor="left",
                               yanchor="top", xshift=4, font=dict(size=11, color=p["muted"]))


def chart(fig: go.Figure, key: str | None = None, **kw):
    return st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False}, **kw)


# ---------------------------------------------------------------- periods & metrics

def periods(end: pd.Timestamp | None = None) -> dict[str, tuple[str, str]]:
    from llmquant.analysis.metrics import default_periods

    rets = returns()
    if end is None and rets is not None:
        end = rets.index.max()
    return default_periods(config(), end)


def period_picker(key: str, label: str = "Période") -> tuple[str, pd.Timestamp, pd.Timestamp]:
    per = periods()
    names = list(per)
    choice = st.segmented_control(label, names, default=names[0], key=key, required=True)
    choice = choice or names[0]
    start, end = per[choice]
    return choice, pd.Timestamp(start), pd.Timestamp(end)


@st.cache_data(show_spinner=False)
def _metrics(rets: pd.DataFrame, start: str, end: str, bench: str) -> pd.DataFrame:
    from llmquant.analysis.metrics import metrics_table

    return metrics_table(rets, {"p": (start, end)}, benchmark_name=bench).droplevel(0)


def metrics_for(period: str, start, end) -> pd.DataFrame:
    """Metrics per series on one period: from metrics.csv when it has the period, else computed."""
    rets = returns()
    file = read_csv(backtest_dir() / "metrics.csv")
    if file is not None and period in set(file["Période"]):
        sub = file[file["Période"] == period].set_index("Stratégie").drop(columns="Période")
        if rets is None or set(rets.columns) <= set(sub.index):
            return sub
    if rets is None:
        return pd.DataFrame()
    return _metrics(rets, str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date()), market())


@st.cache_data(show_spinner=False)
def _sharpe_tests(rets: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    from llmquant.analysis.metrics import sharpe_diff_test

    sub = rets.loc[start:end]
    rows = [{"Stratégie": n, "vs": A_NAME, **sharpe_diff_test(sub[n], sub[A_NAME])}
            for n in sub.columns if n.startswith(("B -", "C -")) and A_NAME in sub]
    return pd.DataFrame(rows)


def sharpe_tests_for(period: str, start, end) -> pd.DataFrame:
    rets = returns()
    file = read_csv(backtest_dir() / "sharpe_tests.csv")
    if file is not None and period in set(file["Période"]):
        sub = file[file["Période"] == period].drop(columns="Période").reset_index(drop=True)
        wanted = {n for n in (rets.columns if rets is not None else []) if n.startswith(("B -", "C -"))}
        if wanted <= set(sub["Stratégie"]):
            return sub
    if rets is None or A_NAME not in rets:
        return pd.DataFrame()
    return _sharpe_tests(rets, str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date()))


def equity(r: pd.Series | pd.DataFrame, base: float = 100.0):
    return base * (1.0 + r.fillna(0.0)).cumprod()


def drawdown(r: pd.Series | pd.DataFrame):
    eq = (1.0 + r.fillna(0.0)).cumprod()
    return eq / eq.cummax() - 1.0
