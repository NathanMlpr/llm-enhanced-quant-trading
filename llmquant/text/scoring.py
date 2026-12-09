"""Anonymize and score earnings filings with the LLM, with resumable CSV caches.

1. ``extract_entities``: the LLM lists the names that identify the company in each raw text
   (``data/anonymization.csv``);
2. ``score_filings``: the text is anonymized with these names and the LLM scores it
   (``data/scores_llm.csv``).
"""
from __future__ import annotations

import json
import logging
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from llmquant.config import ROOT, Config, load_config
from llmquant.text.anonymize import anonymize
from llmquant.text.llm import LLMScorer

log = logging.getLogger(__name__)

COLUMNS = [
    "ticker", "accession", "available_date", "scorer", "model", "prompt_version",
    "tone", "guidance", "results", "risk", "overall", "confidence", "rationale", "scored_at",
]
KEY = ["accession", "prompt_version"]
ABORT_AFTER_FAILURES = 5  # stop early when the provider is unreachable or out of quota
ABORT_AFTER_CONSECUTIVE = 25  # ... or stops answering in the middle of a long run (quota reached)


def cache_path(cfg: Config) -> Path:
    return cfg.data_dir / "scores_llm.csv"


def read_cache(cfg: Config) -> pd.DataFrame:
    """Every cached score (last row wins per key), all models included."""
    path = cache_path(cfg)
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, dtype={"accession": str, "prompt_version": str, "model": str})
    df = df.drop_duplicates(KEY + ["model"], keep="last")
    df["available_date"] = pd.to_datetime(df["available_date"])
    return df


def _append(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.is_file() or path.stat().st_size == 0
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, mode="a", header=header, index=False)


def _read_text(text_path: str) -> str:
    return (ROOT / text_path).read_text(encoding="utf-8", errors="replace")


def _consume(results, on_ok, total: int, what: str) -> int:
    """Iterate LLM results, call ``on_ok(acc, res)`` on successes, stop when the provider fails
    repeatedly. Transient failures are skipped (retried on the next run). Returns the success count."""
    n_ok = n_fail = streak = 0
    for acc, res in results:
        if res.get("retryable"):
            n_fail += 1
            streak += 1
            if (n_ok == 0 and n_fail >= ABORT_AFTER_FAILURES) or streak >= ABORT_AFTER_CONSECUTIVE:
                log.error("%d LLM calls failed in a row (%s); aborting this run", streak, res.get("rationale", "")[:200])
                break
            continue
        streak = 0
        on_ok(acc, res)
        n_ok += 1
        if n_ok % 250 == 0:
            log.info("%s: %d / %d done", what, n_ok, total)
    if n_fail:
        log.warning("%s: %d filings failed with transient API errors; rerun to retry them", what, n_fail)
    log.info("%s: %d filings done", what, n_ok)
    return n_ok


def entities_path(cfg: Config) -> Path:
    return cfg.data_dir / "anonymization.csv"


def read_entities(cfg: Config) -> dict[str, dict]:
    """Cached entity lists, ``{accession: {"company_names": [...], "brands": [...], ...}}``."""
    path = entities_path(cfg)
    if not path.is_file() or path.stat().st_size == 0:
        return {}
    df = pd.read_csv(path, dtype=str).drop_duplicates("accession", keep="last")
    return {a: json.loads(e) for a, e in zip(df["accession"], df["entities"])}


def extract_entities(filings: pd.DataFrame, cfg: Config | None = None, model: str | None = None,
                     client: Any = None) -> dict[str, dict]:
    """Ask the LLM, for each filing not yet in the cache, which names identify the company.
    Rows are appended as they arrive, so an interrupted run resumes where it stopped."""
    cfg = cfg or load_config()
    engine = LLMScorer.from_config(cfg, model=model, client=client)
    cache = read_entities(cfg)
    todo = filings.drop_duplicates("accession")
    todo = todo[~todo["accession"].astype(str).isin(cache)]
    log.info("entities: %d filings, %d to extract", len(filings), len(todo))
    if todo.empty:
        return cache
    meta = todo.set_index("accession")
    path = entities_path(cfg)

    def save(acc: str, res: dict) -> None:
        ent = res["entities"] or {}  # réponse illisible, seules les règles mécaniques s'appliqueront
        row = {"accession": acc, "ticker": meta.loc[acc, "ticker"], "model": res.get("model"),
               "entities": json.dumps(ent, ensure_ascii=False),
               "created_at": datetime.now(UTC).isoformat(timespec="seconds")}
        header = not path.is_file() or path.stat().st_size == 0
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_csv(path, mode="a", header=header, index=False)
        cache[acc] = ent

    items = ((f.accession, _read_text(f.text_path)) for f in todo.itertuples(index=False))
    _consume(engine.run_many(engine.entities, items), save, len(todo), "entities")
    return cache


def score_filings(
    filings: pd.DataFrame,
    cfg: Config | None = None,
    refresh: bool = False,
    limit: int | None = None,
    model: str | None = None,
    client: Any = None,
) -> pd.DataFrame:
    """Score each filing (one row per filing, contract columns), scoring only what is not cached.

    Cache: ``data/scores_llm.csv``, keyed by (accession, prompt_version) and model; rows are
    appended as soon as they are scored, so an interrupted run resumes where it stopped.
    Transient API failures are not cached (they are retried on the next run).
    ``limit`` caps the number of filings newly scored in this call.
    """
    cfg = cfg or load_config()
    engine = LLMScorer.from_config(cfg, model=model, client=client)
    version, model_id = engine.prompt_version, engine.model
    path = cache_path(cfg)

    filings = filings.drop_duplicates("accession").copy()
    filings["accession"] = filings["accession"].astype(str)
    cached = read_cache(cfg)
    cached = cached[(cached["prompt_version"] == version) & (cached["model"] == model_id)]
    done = set() if refresh else set(cached["accession"])
    todo = filings[~filings["accession"].isin(done)]
    if limit is not None:
        todo = todo.head(limit)
    log.info("%d filings, %d cached, %d to score", len(filings), len(done), len(todo))

    meta = todo.set_index("accession")

    def _row(acc: str, res: dict) -> dict:
        f = meta.loc[acc]
        return {
            "ticker": f["ticker"],
            "accession": acc,
            "available_date": pd.Timestamp(f["available_date"]).date().isoformat(),
            "scorer": "llm",
            "model": model_id,
            "prompt_version": version,
            **{k: res.get(k, math.nan) for k in ("tone", "guidance", "results", "risk", "overall", "confidence")},
            "rationale": res.get("rationale", ""),
            "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }

    if len(todo) and cfg.llm.get("anonymize", True):  # le llm ne doit pas reconnaître l'entreprise
        ents = extract_entities(todo, cfg, model=model, client=client)
        todo = todo[todo["accession"].isin(ents)]  # jamais de notation sans la liste de noms
    else:
        ents = None

    if len(todo):
        def _items():
            for f in todo.itertuples(index=False):
                text = _read_text(f.text_path)
                if ents is not None:
                    text = anonymize(text, f.ticker, getattr(f, "company_name", "") or "", ents[f.accession])
                yield f.accession, text

        # chaque note est écrite dès qu'elle arrive, une coupure ne perd rien
        _consume(engine.score_many(_items()), lambda acc, res: _append(path, [_row(acc, res)]), len(todo), "scores")

    out = read_cache(cfg)
    if refresh and len(todo):
        out[COLUMNS].to_csv(path, index=False)  # compact: drop superseded rows
    out = out[(out["prompt_version"] == version) & (out["model"] == model_id)]
    out = out.drop(columns=["ticker", "available_date"]).merge(
        filings[["accession", "ticker", "available_date"]], on="accession", how="inner"
    )
    out["available_date"] = pd.to_datetime(out["available_date"])
    return out[COLUMNS].sort_values(["available_date", "ticker"]).reset_index(drop=True)


def load_scores(cfg: Config) -> pd.DataFrame:
    """Scores used by the strategy: real earnings releases only, and only the model and prompt
    version configured in ``config.yaml`` (scores of another model are never mixed in)."""
    from llmquant.data.edgar import earnings_releases

    df = read_cache(cfg)
    if df.empty:
        return df
    df = df[(df["model"].astype(str) == str(cfg.llm["model"]))
            & (df["prompt_version"].astype(str) == str(cfg.llm["prompt_version"]))]
    valid = set(earnings_releases(cfg)["accession"])
    df = df[df["accession"].isin(valid) & df["overall"].notna()]
    return df.reset_index(drop=True)
