"""Smoke tests of the Streamlit dashboard: every page renders without an exception."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
PAGES = ["views/overview.py", "views/portfolio.py", "views/companies.py", "views/lab.py",
         "views/events.py", "views/method.py"]

sys.path.insert(0, str(APP.parent))


def _universe() -> str:
    from llmquant.config import load_config

    return load_config().universe_name


def _run(page: str | None = None) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    if page:
        at.switch_page(page)
        at.run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page: str) -> None:
    at = _run(page)
    assert not at.exception, [e.value for e in at.exception]
    assert at.title, "page has no title"


def test_overview_periods_and_log() -> None:
    at = _run()
    seg = at.get("segmented_control")[0] if at.get("segmented_control") else None
    if seg is None:
        pytest.skip("no backtest outputs")
    for option in seg.options:
        seg.set_value(option).run()
        assert not at.exception, (option, [e.value for e in at.exception])
    at.toggle(key="ov_log").set_value(True).run()
    assert not at.exception


def test_lab_parameters() -> None:
    at = _run("views/lab.py")
    if not at.slider:
        pytest.skip("no prices")
    at.slider(key=f"lab_k_{_universe()}").set_value(5).run()
    assert not at.exception, [e.value for e in at.exception]
    at.slider(key="lab_w").set_value(0.0).run()
    assert not at.exception, [e.value for e in at.exception]


def test_companies_other_ticker() -> None:
    at = _run("views/companies.py")
    if not at.selectbox:
        pytest.skip("no filings")
    box = at.selectbox(key=f"co_ticker_{_universe()}")
    box.set_value(box.options[-1]).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("page", PAGES)
def test_page_without_outputs(page: str, tmp_path, monkeypatch) -> None:
    """Missing backtest / weights / price files: pages show the command to run instead of failing."""
    import common

    monkeypatch.setattr(common, "BACKTEST_DIR", tmp_path / "backtest")
    monkeypatch.setattr(common, "WEIGHTS_DIR", tmp_path / "weights")
    monkeypatch.setattr(common, "PRICES_PATH", tmp_path / "prices.parquet")
    at = _run(page)
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("page", PAGES)
def test_page_without_llm_scores(page: str, monkeypatch) -> None:
    """No LLM scores and only the momentum results: pages still work."""
    import common

    real_returns = common.returns()
    if real_returns is None:
        pytest.skip("no backtest outputs")
    rets = real_returns.drop(columns=[c for c in real_returns if c.startswith(("B -", "C -"))])
    monkeypatch.setattr(common, "scores", lambda: pd.DataFrame())
    monkeypatch.setattr(common, "returns", lambda: rets)
    at = _run(page)
    assert not at.exception, [e.value for e in at.exception]
