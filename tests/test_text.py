"""Offline tests for the text layer (no API calls)."""
from __future__ import annotations

import json
import math
import threading
from types import SimpleNamespace

import pandas as pd
import pytest

from llmquant.config import Config, load_config
from llmquant.text.anonymize import anonymize, clean_company_name
from llmquant.text.llm import LLMScorer, LLMScores
from llmquant.text.scoring import COLUMNS, read_cache, score_filings

POSITIVE_PR = """\
The Company reported record revenue of $12.4 billion, up 18% year over year, and earnings per share
increased 25%. Operating margin improved to 31%. Demand was strong across all segments and we achieved
excellent results. Given this strong performance, we are raising our full-year outlook and now expect
revenue growth of 15% to 17%. We are confident in our ability to deliver continued growth.
"""
NEGATIVE_PR = """\
The Company reported a net loss of $1.1 billion as revenue declined 14% year over year. Earnings per
share decreased sharply and operating margin fell to 3% due to weak demand, impairment charges and
restructuring costs. We are lowering our full-year guidance and now expect revenue to decline further.
Litigation and adverse regulatory developments create significant uncertainty, and conditions remain difficult.
"""


# --- anonymization -------------------------------------------------------------------------------

def test_clean_company_name():
    assert clean_company_name("JPMORGAN CHASE & CO") == "JPMORGAN CHASE"
    assert clean_company_name("Alphabet Inc.") == "Alphabet"
    assert clean_company_name("MERCK & CO., INC.") == "MERCK"
    assert clean_company_name("CHEVRON CORP /NEW/") == "CHEVRON"


def test_anonymize_apple():
    text = "Apple Inc. (Nasdaq: AAPL) reported. Apple's iPhone sales grew. See investor.apple.com. AAPL rose."
    out = anonymize(text, "AAPL", "APPLE INC", {"brands": ["iPhone"]})
    assert "apple" not in out.lower() and "AAPL" not in out and "iPhone" not in out
    assert out.startswith("The Company (Nasdaq: [TICKER])")
    assert "The Company's [BRAND]" in out and "[WEBSITE]" in out


def test_anonymize_jpmorgan():
    text = "JPMorgan Chase & Co. (NYSE: JPM) reported. J.P. Morgan and JPMorganChase. www.jpmorganchase.com"
    ent = {"company_names": ["JPMorgan Chase", "JPM"], "brands": ["J.P. Morgan"]}
    out = anonymize(text, "JPM", "JPMORGAN CHASE & CO", ent)
    assert "morgan" not in out.lower() and "JPM" not in out
    assert "(NYSE: [TICKER])" in out  # le ticker renvoyé comme nom reste traité comme ticker


def test_anonymize_one_word_name_with_domain():
    text = "Delta (NYSE: DAL) reported. Contact InvestorRelations@delta.com. Delta's results; DELTA rose."
    out = anonymize(text, "DAL", "DELTA AIR LINES, INC.", {"company_names": ["Delta Air Lines", "Delta"]})
    assert "delta" not in out.lower()


def test_anonymize_one_word_name_keeps_common_word():
    text = "Target reported. Sales were above target. TARGET stores grew."
    out = anonymize(text, "TGT", "TARGET CORP", {"company_names": ["Target"]})
    assert "Target" not in out and "TARGET" not in out and "above target" in out


def test_anonymize_name_equal_to_ticker_and_odd_case():
    text = "eBay reported. EBAY rose. Visit www.sherwin.com or ir@ebay.com. McCORMICK REPORTS."
    out = anonymize(text, "EBAY", "EBAY INC", {"company_names": ["eBay"]})
    assert "ebay" not in out.lower() and "[EMAIL]" in out
    out = anonymize(text, "SHW", "SHERWIN WILLIAMS CO", {"company_names": ["Sherwin-Williams"]})
    assert "sherwin" not in out.lower()
    out = anonymize(text, "MKC", "MCCORMICK & CO INC", {"company_names": ["McCormick"]})
    assert "mccormick" not in out.lower()


def test_anonymize_visa_short_ticker():
    text = "Visa Inc. (NYSE: V) reported. Visa's payments volume grew. Category V vitamins (V) are fine."
    out = anonymize(text, "V", "VISA INC.")
    assert "visa" not in out.lower()
    assert "(NYSE: [TICKER])" in out
    assert "Category V vitamins" in out  # bare "V" is not touched
    assert "([TICKER])" in out


def test_anonymize_procter_gamble():
    text = "The Procter & Gamble Company (NYSE:PG) said P&G organic sales rose. Procter and Gamble grew. PG&E."
    out = anonymize(text, "PG", "PROCTER & GAMBLE Co", {"company_names": ["Procter & Gamble", "P&G"]})
    assert "procter" not in out.lower() and "P&G" not in out
    assert "(NYSE:[TICKER])" in out and "PG&E" in out
    assert out.startswith("The Company (")


def test_anonymize_without_entities_keeps_mechanical_rules():
    out = anonymize("Apple Inc. (Nasdaq: AAPL) sold more iPhone units.", "AAPL", "APPLE INC")
    assert out == "The Company (Nasdaq: [TICKER]) sold more iPhone units."


def test_anonymize_keeps_unrelated_text():
    text = "Revenue grew 5% in the Americas."
    assert anonymize(text, "MA", "Mastercard Inc") == text


@pytest.mark.parametrize("line, date", [
    ("SANTA CLARA, Calif., Aug. 1, 2024 – Intel Corporation today reported", "Aug. 1, 2024"),
    ("REDMOND, Wash. — April 25, 2023 — Intel Corp. today reported", "April 25, 2023"),
    ("NEW YORK--(BUSINESS WIRE)--Intel today reported", None),
    ("PURCHASE, N.Y., Feb. 9, 2023 /PRNewswire/ -- Intel today reported", "Feb. 9, 2023"),
    ("MINNETONKA, Minn. (October 14, 2020) – Intel today reported", "October 14, 2020"),
    ("SANTA CLARA, Calif.—Nov. 17, 2026―Intel today reported", "Nov. 17, 2026"),
    ("CHICAGO, IL - Intel today reported", None),
])
def test_anonymize_dateline(line, date):
    out = anonymize("Intel Reports Results\n" + line, "INTC", "INTEL CORP")
    expected = f"[LOCATION], {date} -- " if date else "[LOCATION] -- "
    assert out.splitlines()[1] == expected + "The Company today reported"


def test_anonymize_address_and_phone():
    text = ("Intel Corporation\n2200 Mission College Blvd.\nSanta Clara, CA 95054-1549\n"
            "JPMorgan Chase & Co. 383 Madison Avenue, New York, NY 10179-0001 NYSE symbol: JPM\n"
            "Investor Relations, (408) 765-1480")
    out = anonymize(text, "INTC", "INTEL CORP", {"company_names": ["JPMorgan Chase"]})
    assert out.splitlines()[:3] == ["The Company", "[ADDRESS]", "[ADDRESS]"]
    assert "Madison" not in out and "10179" not in out and "[ADDRESS] NYSE symbol" in out
    assert out.endswith("Investor Relations, [PHONE]")


def test_anonymize_people_and_places():
    text = ("“A disappointing quarter,” said Pat Gelsinger, Intel CEO. Gelsinger added that demand was weak. "
            "Contact: Jane Q. Roe. Our Santa Clara campus and the Mission College site.")
    ent = {"people": ["Pat Gelsinger", "Gelsinger", "Jane Q. Roe"], "places": ["Santa Clara", "Mission College"]}
    out = anonymize(text, "INTC", "INTEL CORP", ent)
    for leak in ("Gelsinger", "Roe", "Santa Clara", "Mission College"):
        assert leak not in out
    assert "said [PERSON], the Company CEO. [PERSON] added" in out
    assert "Our [LOCATION] campus and the [LOCATION] site." in out


def test_anonymize_brands():
    text = ("Milestones on Intel 18A, Panther Lake and Intel Core Ultra; Altera and Mobileye revenue. "
            "Our brands include Tide®, Always® and Gain®. Gain on sale was $3 million, small gains.")
    ent = {"company_names": ["Intel"], "brands": ["Intel 18A", "Panther Lake", "Intel Core Ultra", "Altera",
                                                  "Mobileye", "Tide®", "Always", "Gain®"]}
    out = anonymize(text, "INTC", "INTEL CORP", ent)
    assert "Company 18A" not in out and "18A" not in out and "Lake" not in out
    assert out.startswith("Milestones on [BRAND], [BRAND] and [BRAND]; [BRAND] and [BRAND] revenue.")
    assert "include [BRAND], [BRAND] and [BRAND]." in out
    assert out.endswith("Gain on sale was $3 million, small gains.")  # mot courant, masqué seulement avec ®
    assert anonymize("Disney+ subscribers grew", "DIS", "WALT DISNEY CO", {"brands": ["Disney+"]}) == "[BRAND] subscribers grew"


def test_anonymize_keeps_financial_content():
    text = ("Three Months Ended\nOctober 26, 2025 | October 27, 2024\n"
            "Data Center revenue was $107.6 billion, up 21%. Cloud revenue grew 5% to $1,234 million.\n"
            "Gaming | 4,265 | 3,279 | 30%\nOperating income (loss) | $(1,234) | 12.5%")
    for tk, name in (("NVDA", "NVIDIA CORP"), ("JPM", "JPMORGAN CHASE & CO"), ("HD", "HOME DEPOT, INC.")):
        assert anonymize(text, tk, name) == text


# --- LLM scorer (fake clients) -------------------------------------------------------------------

class FakeCompletions:
    def __init__(self, response=None, exc=None):
        self.response, self.exc, self.calls = response, exc, []
        self.lock = threading.Lock()

    def create(self, **kwargs):
        with self.lock:
            self.calls.append(kwargs)
        if self.exc is not None:
            raise self.exc
        return self.response


class FakeClient:
    def __init__(self, response=None, exc=None):
        self.completions = FakeCompletions(response, exc)
        self.chat = SimpleNamespace(completions=self.completions)


def fake_client(response=None, exc=None):
    return FakeClient(response, exc)


def chat_response(content: str, finish="stop"):
    msg = SimpleNamespace(content=content, role="assistant")
    return SimpleNamespace(model="claude-haiku-5-5", choices=[SimpleNamespace(message=msg, finish_reason=finish)],
                           usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=300))


def ok_response(overall=0.6):
    return chat_response(json.dumps({"rationale": "Strong quarter with raised guidance.", "tone": 0.5,
                                     "guidance": 0.4, "results": 0.7, "risk": 0.1, "overall": overall,
                                     "confidence": 0.8}))


def user_content(call):
    return call["messages"][1]["content"]


def test_llm_scorer_parsed(tmp_path):
    client = fake_client(ok_response())
    scorer = LLMScorer(client=client, raw_dir=tmp_path)
    res = scorer.score("Some press release", accession="0000-1")
    assert res["overall"] == 0.6 and res["confidence"] == 0.8 and not res["retryable"]
    call = client.completions.calls[0]
    assert call["messages"][0]["role"] == "system"
    assert "Some press release" in user_content(call)
    assert (tmp_path / "0000-1.json").is_file()


def test_llm_scorer_json_in_fences():
    resp = chat_response('```json\n{"rationale": "ok", "tone": 0, "guidance": 0, "results": 0, '
                         '"risk": 0, "overall": -0.3, "confidence": 0.5}\n```')
    assert LLMScorer(client=fake_client(resp)).score("text")["overall"] == -0.3


def test_llm_scorer_content_filter(tmp_path):
    resp = chat_response("", finish="content_filter")
    res = LLMScorer(client=fake_client(resp), raw_dir=tmp_path).score("text", accession="0000-2")
    assert math.isnan(res["overall"]) and "refused" in res["rationale"]
    assert not res["retryable"]


def test_llm_scorer_invalid_output():
    res = LLMScorer(client=fake_client(chat_response('{"tone": 0.1'))).score("text")
    assert math.isnan(res["overall"]) and not res["retryable"]


def test_llm_scores_clip():
    s = LLMScores(tone=1.4, guidance=-2, results=0, risk=0, overall=0, confidence=1.5, rationale="x")
    assert s.tone == 1.0 and s.guidance == -1.0 and s.confidence == 1.0


def test_llm_truncation_note():
    client = fake_client(ok_response())
    res = LLMScorer(client=client).score("a" * 400_010)
    assert "truncated" in res["rationale"]
    assert len(user_content(client.completions.calls[0])) < 400_200


# --- score_filings cache / resume ----------------------------------------------------------------

@pytest.fixture
def setup(tmp_path):
    raw = dict(load_config().raw)
    raw["paths"] = {"data": str(tmp_path / "data"), "outputs": str(tmp_path / "out")}
    raw["llm"] = {**raw["llm"], "max_concurrency": 2}
    cfg = Config(raw)
    rows = []
    for i, (tk, name, txt) in enumerate([
        ("AAPL", "Apple Inc.", "Apple Inc. (Nasdaq: AAPL) " + POSITIVE_PR),
        ("V", "Visa Inc.", "Visa Inc. (NYSE: V) " + NEGATIVE_PR),
        ("KO", "COCA COLA CO", "The Coca-Cola Company " + POSITIVE_PR),
    ]):
        p = tmp_path / f"{i}.txt"
        p.write_text(txt)
        rows.append({"ticker": tk, "company_name": name, "accession": f"acc-{i}",
                     "available_date": pd.Timestamp(f"2024-0{i + 1}-15"), "text_path": str(p),
                     "n_chars": len(txt)})
    return cfg, pd.DataFrame(rows)


def test_score_filings_llm_resume(setup):
    cfg, filings = setup
    c1 = fake_client(ok_response())
    out1 = score_filings(filings, cfg=cfg, limit=2, client=c1)
    assert len(out1) == 2 and len(c1.completions.calls) == 4  # liste de noms puis note, pour 2 communiqués
    assert len(pd.read_csv(cfg.data_dir / "anonymization.csv")) == 2
    sent = " ".join(user_content(c) for c in c1.completions.calls if "Score this" in user_content(c))  # appels de notation
    assert "Apple" not in sent and "Visa" not in sent and "[TICKER]" in sent  # anonymized
    assert (cfg.data_dir / "llm_raw" / "acc-0.json").is_file()

    c2 = fake_client(ok_response(0.2))
    out2 = score_filings(filings, cfg=cfg, client=c2)
    assert len(c2.completions.calls) == 2 and len(out2) == 3  # only the missing filing is scored
    assert out2.set_index("accession").loc["acc-2", "overall"] == 0.2
    assert out2.set_index("accession").loc["acc-0", "overall"] == 0.6
    assert len(read_cache(cfg)) == 3 and list(out2.columns) == COLUMNS


def test_score_filings_transient_errors_not_cached(setup):
    import httpx
    import openai

    cfg, filings = setup
    req = httpx.Request("POST", "http://127.0.0.1:8317/v1/chat/completions")
    err = openai.APIConnectionError(request=req)
    out = score_filings(filings, cfg=cfg, client=fake_client(exc=err))
    assert len(out) == 0
    c = fake_client(ok_response())
    assert len(score_filings(filings, cfg=cfg, client=c)) == 3


def test_score_filings_aborts_when_provider_down(setup, monkeypatch):
    import httpx
    import openai

    import llmquant.text.scoring as scoring

    cfg, filings = setup
    monkeypatch.setattr(scoring, "ABORT_AFTER_FAILURES", 2)
    many = pd.concat([filings.assign(accession=filings["accession"] + f"-{i}") for i in range(10)])
    err = openai.APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
    client = fake_client(exc=err)
    assert len(score_filings(many, cfg=cfg, client=client)) == 0
    assert len(client.completions.calls) < len(many)
