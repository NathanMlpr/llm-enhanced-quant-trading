"""LLM scorer: a language model reads an (anonymized) earnings press release and returns scores.

Provider-agnostic: any OpenAI-compatible Chat Completions endpoint. The endpoint, model and
API-key variable come from ``config.yaml`` (``llm`` section). The answer is requested as JSON
matching ``LLMScores`` (asked for in the prompt) and validated with Pydantic. Raw responses are saved
to ``data/llm_raw/{accession}.json`` for traceability.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import pydantic
from pydantic import BaseModel, BeforeValidator, Field

from llmquant.config import ROOT

log = logging.getLogger(__name__)

MAX_CHARS = 400_000  # au-delà le texte est tronqué, très rare pour un communiqué
DEFAULT_MAX_TOKENS = 8_000
SCORE_FIELDS = ("tone", "guidance", "results", "risk", "overall", "confidence")
USER_AGENT = "llmquant-scorer/0.1"


def _clip(lo: float, hi: float) -> Callable[[Any], float]:
    def f(v: Any) -> float:
        return min(hi, max(lo, float(v)))
    return f


Score = Annotated[float, BeforeValidator(_clip(-1.0, 1.0)), Field(ge=-1.0, le=1.0)]
Unit = Annotated[float, BeforeValidator(_clip(0.0, 1.0)), Field(ge=0.0, le=1.0)]


class Entities(BaseModel):
    """Names that identify the company, found by the LLM (see ENTITY_PROMPT)."""

    company_names: list[str] = []
    brands: list[str] = []
    people: list[str] = []
    places: list[str] = []


class LLMScores(BaseModel):
    """Answer expected from the model (see SYSTEM_PROMPT); out-of-range values are clipped."""

    rationale: str
    tone: Score
    guidance: Score
    results: Score
    risk: Score
    overall: Score
    confidence: Unit


SYSTEM_PROMPT = """\
You are a buy-side equity analyst. You read one quarterly earnings press release (an exhibit to an \
SEC Form 8-K, item 2.02) and assess, from this document alone, how good or bad the news it contains \
is for the company's shareholders.

The document has been anonymized: the company is called "the Company", its ticker "[TICKER]", its \
website "[WEBSITE]", its product, brand or subsidiary names "[BRAND]", people "[PERSON]" and specific \
places "[LOCATION]". Do not try to identify the \
company, its industry peers or the period beyond what the text states, and do not use any knowledge \
from outside the document (in particular, nothing you may know about later events, the stock price \
or analyst consensus). Judge only what is written.

Where the document itself gives reference points (prior-year or prior-quarter figures, previously \
issued guidance, targets, management's own expectations), judge the information relative to them: \
beating one's own prior guidance is better than merely growing; growth that slows sharply versus \
earlier periods is worse than the headline suggests. Look past promotional language and focus on \
substance (numbers, changes in guidance, one-off items, impairments, restructurings, litigation, \
liquidity). Ignore the standard forward-looking-statements disclaimer.

Score each dimension on a continuous scale from -1 to +1 (0 = neutral or no information):
- tone: management's overall tone. -1 = clearly negative or defensive; 0 = neutral or mixed; \
+1 = clearly confident and upbeat.
- guidance: outlook and forward-looking statements. -1 = guidance cut or withdrawn, sharply \
worse outlook; -0.5 = cautious or modestly lowered; 0 = no guidance, or guidance maintained; \
+0.5 = modestly raised or improving outlook; +1 = strong raise or much better outlook.
- results: quality of the reported quarter (revenue and earnings growth, margins, cash flow) \
versus prior periods and any expectations stated in the document. -1 = sharp deterioration or large \
losses; 0 = flat or mixed; +1 = strong, broad-based improvement or record results.
- risk: risks disclosed or implied. -1 = severe new risks (large impairments, liquidity stress, \
major litigation or regulatory action, collapsing demand); 0 = usual business risks; +1 = no \
notable risks, very clean quarter.
- overall: your overall assessment of how favourable this release is for the stock over the next \
quarter, weighing all of the above. It need not be an average of the other scores.
- confidence: from 0 to 1, how confident you are in the overall score given how informative the \
document is (short or purely procedural documents deserve low confidence).

Use the full scale: reserve values beyond +/-0.7 for clearly exceptional news, and use small \
values for ordinary quarters. Write the rationale in English, 1 to 3 sentences, citing the key facts \
from the document that drive the overall score.

Answer with a single JSON object and nothing else, with exactly these keys: "rationale" (string), "tone", "guidance", "results", "risk", "overall" (numbers between -1 and 1) and "confidence" (number between 0 and 1)."""

USER_TEMPLATE = """\
<document>
{text}
</document>

Score this earnings press release according to the instructions."""

ENTITY_PROMPT = """\
You prepare an earnings press release for anonymization: another model will later read it without \
knowing which company it is about. List every name in the document that would let a reader \
recognize the company. Copy each name exactly as it is written in the text.

- company_names: the company's own names and short names (e.g. "Alphabet", "Google"), former \
names, and the names of its parent or holding entity. Not the names of other companies.
- brands: names specific to the company: brands, products and product lines, services, \
platforms and technologies, drugs, stores and banners, subsidiaries, divisions and segments with a \
proper name, acquired or merged companies, joint ventures, franchises, events, programs; also \
partners, customers or suppliers named in the text when they point to the company.
- people: every person named (executives, directors, investor-relations and media contacts), as \
written, plus surnames used alone.
- places: places specific to the company (headquarters city, named plants, mines, fields, sites, \
campuses). Not countries, US states or broad regions.

Do not list: generic words (revenue, cloud, data center, retail); segment or business-line names \
that only describe an activity or a region ("Commercial Banking", "Home Lending", "Wearables", \
"North America"), unless they contain a proper name; accounting terms, months, numbers; the stock \
ticker, web or e-mail addresses (handled separately); the stock exchange, the SEC or the wire \
service. Write names without the ® or ™ symbols. If a category is empty, return an empty list.

Answer with a single JSON object and nothing else: {"company_names": [...], "brands": [...], \
"people": [...], "places": [...]}."""


def load_dotenv(paths: Iterable[str | Path] | None = None) -> None:
    """Minimal ``.env`` loader (KEY=VALUE lines) for ``.env.local`` then ``.env``; never overrides
    variables already set in the environment."""
    for path in paths or (ROOT / ".env.local", ROOT / ".env"):
        path = Path(path)
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.removeprefix("export ").partition("=")
            key, value = key.strip(), value.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = value


def _nan_result(rationale: str, retryable: bool = False) -> dict:
    out: dict[str, Any] = {k: math.nan for k in SCORE_FIELDS}
    out["rationale"] = rationale
    out["retryable"] = retryable
    return out


def _dump(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump(mode="json")
        except Exception:  # noqa: BLE001 - traceability only
            pass
    return repr(obj)


_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(content: str, model: type[BaseModel] = LLMScores) -> BaseModel:
    """Parse the model's JSON answer; tolerates code fences or text around the JSON object."""
    try:
        return model.model_validate_json(content)
    except pydantic.ValidationError:
        m = _JSON_OBJECT.search(content or "")
        if not m:
            raise
        return model.model_validate_json(m.group(0))


def parse_scores(content: str) -> LLMScores:
    return parse_json(content, LLMScores)


class LLMScorer:
    """Score press releases with a chat model behind an OpenAI-compatible endpoint.

    ``client`` can be injected (tests use a fake client); otherwise ``openai.OpenAI`` is created
    lazily with ``base_url`` and the API key read from ``api_key_env`` (environment, ``.env.local``
    or ``.env`` at the repo root). Each document is its own conversation.
    """

    def __init__(
        self,
        model: str = "claude-haiku-5-5",
        base_url: str = "http://127.0.0.1:8317/v1",
        api_key_env: str = "LLMQUANT_PROXY_KEY",
        prompt_version: str = "v1",
        max_concurrency: int = 4,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        raw_dir: str | Path | None = None,
        client: Any = None,
        max_retries: int = 4,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.prompt_version = prompt_version
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_tokens = max_tokens
        self.raw_dir = Path(raw_dir) if raw_dir else None
        self.max_retries = max_retries
        self._client = client

    @classmethod
    def from_config(cls, cfg: Any, model: str | None = None, client: Any = None) -> LLMScorer:
        llm = cfg.llm
        return cls(
            model=model or llm["model"],
            base_url=llm["base_url"],
            api_key_env=llm["api_key_env"],
            prompt_version=str(llm.get("prompt_version", "v1")),
            max_concurrency=llm.get("max_concurrency", 4),
            max_tokens=llm.get("max_tokens", DEFAULT_MAX_TOKENS),
            raw_dir=cfg.data_dir / "llm_raw",
            client=client,
        )

    @property
    def client(self) -> Any:
        if self._client is None:
            import openai

            load_dotenv()
            key = os.environ.get(self.api_key_env)
            if not key:
                raise RuntimeError(
                    f"Missing API key: set {self.api_key_env} in the environment or in .env.local"
                )
            self._client = openai.OpenAI(
                base_url=self.base_url,
                api_key=key,
                max_retries=self.max_retries,
                timeout=300.0,
                default_headers={"User-Agent": USER_AGENT},
            )
        return self._client

    def _save_raw(self, name: str | None, payload: dict) -> None:
        if not (self.raw_dir and name):
            return
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        path = self.raw_dir / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    def _chat(self, system: str, user: str, raw_name: str | None,
              max_tokens: int | None = None, **extra) -> tuple[str, str | None, str] | dict:
        """One API call. Returns ``(content, finish_reason, model)``, or an error result
        (``retryable=True`` for transient API failures, which must not be cached)."""
        import openai

        max_tokens = max_tokens or self.max_tokens
        meta = {"name": raw_name, "model": self.model, "base_url": self.base_url,
                "prompt_version": self.prompt_version, "n_chars": len(user),
                "requested_at": datetime.now(UTC).isoformat(timespec="seconds")}
        try:
            resp = self.client.chat.completions.create(
                model=self.model, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **extra)
        except (openai.AuthenticationError, openai.PermissionDeniedError):
            raise  # clé invalide, inutile de continuer le lot
        except openai.RateLimitError as e:
            log.warning("%s: rate limited after retries: %s", raw_name, e)
            return _nan_result(f"API rate limit error: {e}", retryable=True)
        except openai.APIStatusError as e:
            log.error("%s: API status error %s: %s", raw_name, e.status_code, e)
            return _nan_result(f"API error {e.status_code}: {e}", retryable=True)
        except openai.APIConnectionError as e:
            log.error("%s: API connection error: %s", raw_name, e)
            return _nan_result(f"API connection error: {e}", retryable=True)
        model = getattr(resp, "model", None) or self.model
        choice = resp.choices[0] if getattr(resp, "choices", None) else None
        finish = getattr(choice, "finish_reason", None)
        content = getattr(getattr(choice, "message", None), "content", None) or ""
        self._save_raw(raw_name, {**meta, "finish_reason": finish, "response": _dump(resp)})  # trace de chaque réponse
        if finish == "length" and max_tokens == self.max_tokens:
            log.warning("%s: response cut, retry with %d tokens", raw_name, 4 * max_tokens)
            return self._chat(system, user, raw_name, 4 * max_tokens, **extra)  # la réflexion a mangé le budget
        return content, finish, model

    @staticmethod
    def _truncate(text: str, accession: str | None) -> tuple[str, str]:
        if len(text) <= MAX_CHARS:
            return text, ""
        log.warning("%s: text has %d chars, truncated to %d", accession, len(text), MAX_CHARS)
        return text[:MAX_CHARS], f" [Input truncated from {len(text)} to {MAX_CHARS} characters.]"

    def entities(self, text: str, accession: str | None = None) -> dict:
        """Names that identify the company in the raw ``text`` (input of ``anonymize``).
        Returns ``{"entities": {...}, "model": ..., "retryable": False}`` or an error result."""
        text, _ = self._truncate(text, accession)
        # une liste de noms ne demande pas de réflexion, 6 fois moins de jetons écrits
        out = self._chat(ENTITY_PROMPT, f"<document>\n{text}\n</document>",
                         f"{accession}-entities" if accession else None, reasoning_effort="none")
        if isinstance(out, dict):
            return out
        content, finish, model = out
        try:
            ent = parse_json(content, Entities).model_dump()
        except pydantic.ValidationError as e:
            log.warning("%s: entity list failed validation (finish_reason=%s): %s", accession, finish, e)
            return {"entities": None, "model": model, "retryable": False}
        return {"entities": ent, "model": model, "retryable": False}

    def score(self, text: str, accession: str | None = None) -> dict:
        """Score one (anonymized) document. Returns the score fields, ``rationale``, ``model`` and
        ``retryable`` (transient API failures, not cached). Authentication errors are raised."""
        text, note = self._truncate(text, accession)
        out = self._chat(SYSTEM_PROMPT, USER_TEMPLATE.format(text=text), accession)
        if isinstance(out, dict):
            return out
        content, finish, model = out
        if finish == "content_filter":
            log.warning("%s: response blocked by content filter", accession)
            return {**_nan_result("Model refused / content filter; no scores." + note), "model": model}
        if finish == "length":
            log.warning("%s: response cut (max_tokens)", accession)
            return {**_nan_result("Response cut by max_tokens; no scores." + note), "model": model}
        try:
            parsed = parse_scores(content)
        except pydantic.ValidationError as e:
            log.warning("%s: output failed schema validation: %s", accession, e)
            return {**_nan_result(f"Model output did not match the schema (finish_reason={finish})." + note),
                    "model": model}
        out = parsed.model_dump()
        out["rationale"] = out["rationale"].strip() + note
        out["model"] = model
        out["retryable"] = False
        return out

    def run_many(self, fn: Callable[[str, str], dict], items: Iterable[tuple[str, str]]) -> Iterator[tuple[str, dict]]:
        """Apply ``fn(text, accession)`` to ``(accession, text)`` pairs concurrently; yields
        ``(accession, result)`` as they finish.

        ``items`` is consumed lazily: at most ``2 * max_concurrency`` texts are in memory or in
        flight, so a long run starts calling the API at once and keeps a small footprint.
        """
        it = iter(items)
        pending: dict = {}
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:

            def fill() -> None:
                while len(pending) < 2 * self.max_concurrency:
                    try:
                        acc, text = next(it)
                    except StopIteration:
                        return
                    pending[pool.submit(fn, text, acc)] = acc

            try:
                fill()
                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        acc = pending.pop(fut)
                        yield acc, fut.result()
                    fill()
            except BaseException:
                for f in pending:
                    f.cancel()
                raise

    def score_many(self, items: Iterable[tuple[str, str]]) -> Iterator[tuple[str, dict]]:
        return self.run_many(self.score, items)
