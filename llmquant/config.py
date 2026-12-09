"""Chargement de la configuration (config.yaml) et chemins du projet."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def universe_name(self) -> str:
        """Active universe: ``with_universe()``, else ``LLMQUANT_UNIVERSE``, else ``universe`` in config.yaml."""
        return self.raw.get("_universe") or os.environ.get("LLMQUANT_UNIVERSE") or str(self.raw["universe"])

    @property
    def universe_names(self) -> list[str]:
        return list(self.raw["universes"])

    def universe_spec(self, name: str | None = None) -> dict[str, Any]:
        """``universes.<name>`` section (a fixed list of tickers or a membership file)."""
        name = name or self.universe_name
        if name not in self.raw["universes"]:
            raise KeyError(f"unknown universe {name!r}; available: {self.universe_names}")
        return dict(self.raw["universes"][name])

    def with_universe(self, name: str) -> "Config":
        """Same configuration with another active universe."""
        if name not in self.universe_names:
            raise KeyError(f"unknown universe {name!r}; available: {self.universe_names}")
        return Config({**self.raw, "_universe": name})

    @property
    def universe(self) -> list[str]:
        """Every tradable ticker of the active universe (all past and present index members)."""
        from llmquant.data.universe import load_universe

        return load_universe(self).tickers

    @property
    def benchmarks(self) -> dict[str, str]:
        """ETFs of the active universe (version D)."""
        return dict(self.universe_spec().get("benchmarks") or {})

    @property
    def dates(self) -> dict[str, str]:
        return dict(self.raw["dates"])

    @property
    def strategy(self) -> dict[str, Any]:
        """``strategy`` section, overridden by ``universes.<active>.strategy`` (e.g. top_k)."""
        return {**self.raw["strategy"], **(self.universe_spec().get("strategy") or {})}

    @property
    def llm(self) -> dict[str, Any]:
        return dict(self.raw["llm"])

    @property
    def sec(self) -> dict[str, Any]:
        sec = dict(self.raw["sec"])
        sec["user_agent"] = os.environ.get("SEC_USER_AGENT", sec["user_agent"])
        return sec

    @property
    def data_dir(self) -> Path:
        return ROOT / self.raw["paths"]["data"]

    @property
    def outputs_dir(self) -> Path:
        return ROOT / self.raw["paths"]["outputs"]

    @property
    def backtest_dir(self) -> Path:
        """``outputs/backtest/<universe>``: results of the active universe."""
        return self.outputs_dir / "backtest" / self.universe_name


def load_config(path: str | Path | None = None, universe: str | None = None) -> Config:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = Config(yaml.safe_load(f))
    return cfg.with_universe(universe) if universe else cfg
