"""Offline tests for the data layer (no network)."""
import pandas as pd

from llmquant.data.edgar import (
    available_date,
    html_to_text,
    parse_filing_index,
    select_exhibit,
    to_new_york,
)

CAL = pd.DatetimeIndex(["2024-07-02", "2024-07-03", "2024-07-05", "2024-07-08"])  # July 4th closed


def test_available_date_before_open_is_same_day():
    assert available_date(pd.Timestamp("2024-07-03 06:30"), CAL) == pd.Timestamp("2024-07-03")


def test_available_date_at_or_after_open_is_next_trading_day():
    assert available_date(pd.Timestamp("2024-07-03 09:30"), CAL) == pd.Timestamp("2024-07-05")
    assert available_date(pd.Timestamp("2024-07-03 16:05"), CAL) == pd.Timestamp("2024-07-05")


def test_available_date_holiday_and_weekend():
    assert available_date(pd.Timestamp("2024-07-04 07:00"), CAL) == pd.Timestamp("2024-07-05")
    assert available_date(pd.Timestamp("2024-07-06 10:00"), CAL) == pd.Timestamp("2024-07-08")


def test_available_date_without_calendar_uses_weekdays():
    assert available_date(pd.Timestamp("2030-01-04 17:00")) == pd.Timestamp("2030-01-07")  # Fri -> Mon


def test_acceptance_is_converted_from_utc():
    assert to_new_york("2026-10-13T10:30:38.000Z") == pd.Timestamp("2026-10-13 06:30:38")  # EDT
    assert to_new_york("2018-02-01T21:30:17.000Z") == pd.Timestamp("2018-02-01 16:30:17")  # EST


def test_html_to_text_keeps_tables_and_drops_hidden():
    html = """<html><head><style>p{}</style></head><body>
    <div style="display:none"><ix:header>hidden xbrl</ix:header></div>
    <p><span>Revenue</span><span> grew&nbsp;&nbsp;12%</span></p>
    <table><tr><td>Net sales</td><td>$</td><td>1,234</td><td></td><td>(5</td><td>)%</td></tr>
    <tr><td> </td></tr></table><p>Outlook   raised.</p></body></html>"""
    text = html_to_text(html)
    assert text.splitlines() == ["Revenue grew 12%", "Net sales | 1,234 | (5)%", "Outlook raised."]


INDEX_HTML = """<table class="tableFile" summary="Document Format Files">
<tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>
<tr><td>1</td><td>8-K</td><td><a href="/ix?doc=/Archives/edgar/data/1/0001/x-8k.htm">x-8k.htm</a></td><td>8-K</td><td>1</td></tr>
<tr><td>2</td><td>SUPPLEMENT</td><td><a href="/Archives/edgar/data/1/0001/ex992.htm">ex992.htm</a></td><td>EX-99.2</td><td>1</td></tr>
<tr><td>3</td><td>PRESS RELEASE</td><td><a href="/Archives/edgar/data/1/0001/ex991.htm">ex991.htm</a></td><td>EX-99.1</td><td>1</td></tr>
<tr><td>4</td><td></td><td><a href="/Archives/edgar/data/1/0001/logo.jpg">logo.jpg</a></td><td>GRAPHIC</td><td>1</td></tr>
<tr><td></td><td>Complete submission text file</td><td><a href="/Archives/edgar/data/1/0001/0001.txt">0001.txt</a></td><td></td><td>1</td></tr>
</table>"""


def test_parse_index_and_select_ex991():
    docs = parse_filing_index(INDEX_HTML)
    assert [d["type"] for d in docs] == ["8-K", "EX-99.2", "EX-99.1", "GRAPHIC", ""]
    assert docs[0]["url"] == "https://www.sec.gov/Archives/edgar/data/1/0001/x-8k.htm"
    assert select_exhibit(docs)["name"] == "ex991.htm"


def test_select_exhibit_fallbacks():
    docs = [{"type": "8-K", "name": "main.htm", "description": "8-K", "url": "u1"},
            {"type": "EX-99.2", "name": "ex992.htm", "description": "", "url": "u2"},
            {"type": "EX-99.01", "name": "ex9901.htm", "description": "", "url": "u3"}]
    assert select_exhibit(docs)["url"] == "u3"            # EX-99.01 counts as 99.1
    assert select_exhibit(docs[:2])["url"] == "u2"        # first EX-99*
    assert select_exhibit(docs[:1])["url"] == "u1"        # primary document
    assert select_exhibit([{"type": "EX-99.1", "name": "x.pdf", "description": "", "url": "p"}]) is None


def test_html_to_text_strips_sgml_wrapper_source_newlines_and_bullets():
    html = """<DOCUMENT>
<TYPE>EX-99.1
<SEQUENCE>2
<FILENAME>ex991.htm
<DESCRIPTION>EXHIBIT 99.1
<TEXT>
<html><body><p>Results include a charge
related to tax reform</p>
<table><tr><td>•</td><td>Revenue was $28.9 billion</td></tr></table></body></html>
</TEXT>
</DOCUMENT>"""
    assert html_to_text(html).splitlines() == ["Results include a charge related to tax reform",
                                               "• Revenue was $28.9 billion"]
    assert html_to_text(html.encode()).startswith("Results include")


def test_select_exhibit_uses_description_when_mislabelled():
    docs = [{"type": "8-K", "name": "8k.htm", "description": "FORM 8-K", "url": "u1"},
            {"type": "EX-95.1", "name": "pr.htm", "description": "Q3FY20 PRESS RELEASE", "url": "u2"},
            {"type": "EX-99.2", "name": "cfo.htm", "description": "CFO COMMENTARY", "url": "u3"}]
    assert select_exhibit(docs)["url"] == "u2"


def test_html_to_text_drops_doctype_and_comments():
    html = '<!DOCTYPE html PUBLIC "-//W3C//DTD HTML 4.01//EN"><html><!-- Workiva --><body><p>Hi</p></body></html>'
    assert html_to_text(html) == "Hi"
