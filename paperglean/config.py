"""Load and validate runtime settings and credentials."""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from importlib.resources.abc import Traversable
from math import isfinite
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values

from paperglean.models import Bucket, DecisionType
from paperglean.paths import RESOURCES, UserPaths, shared_paths, user_paths
from paperglean.venues import VENUES

CONFERENCES = {key: venue.name for key, venue in VENUES.items() if venue.bucket == Bucket.CONFERENCE}


class ConfigError(ValueError):
    """A configuration file is missing, malformed, or invalid."""


@dataclass(frozen=True, kw_only=True)
class GateSettings:
    C: float
    n_background: int
    w_seed: float
    w_pos: dict[int, float]
    w_neg: dict[int, float]


@dataclass(frozen=True, kw_only=True)
class DiscoverySettings:
    papers_per_cluster: int
    rebuild_days: int
    adjacent_share: float


@dataclass(frozen=True, kw_only=True)
class PDFSettings:
    timeout_seconds: float
    max_bytes: int


@dataclass(frozen=True, kw_only=True)
class Settings:
    journals: dict[str, Any]
    decision_overrides: dict[str, dict[str, DecisionType]]
    try_factor: int
    arxiv_window_days: int
    gate: GateSettings
    discovery: DiscoverySettings
    embedding: dict[str, Any]
    llm: dict[str, Any]
    pdf: PDFSettings
    web_port: int
    env: Mapping[str, str] = field(repr=False)

    def require_llm_model(self) -> str:
        return _text(self.llm.get("model"), self.llm["model_env"])


def _read_yaml(path: Traversable) -> tuple[bytes, dict[str, Any]]:
    try:
        content = path.read_bytes()
        data = yaml.safe_load(content.decode("utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"Could not read {path}: {exc}") from exc
    return content, _mapping(data, str(path))


def _mapping(value: Any, name: str) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be a mapping")
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a nonempty string")
    return value


def _strings(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ConfigError(f"{name} must be a list of strings")
    return tuple(_text(item, name) for item in value)


def _integer(value: Any, name: str, minimum: int, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        bounds = f"{minimum}–{maximum}" if maximum is not None else f"at least {minimum}"
        raise ConfigError(f"{name} must be an integer ({bounds})")
    return value


def _number(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if (
        type(value) not in (int, float)
        or value < 0
        or (value == 0 and not allow_zero)
        or not isfinite(value)
    ):
        kind = "nonnegative" if allow_zero else "positive"
        raise ConfigError(f"{name} must be a finite {kind} number")
    return float(value)


def _boolean(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ConfigError(f"{name} must be true or false")
    return value


def _date(value: Any, name: str) -> date:
    if type(value) is date:
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise ConfigError(f"{name} must be a date in YYYY-MM-DD format")


def _gate_weights(
    raw: Any, name: str, scores: set[int], defaults: dict[int, float] | None
) -> dict[int, float]:
    weights = {} if defaults is None else defaults.copy()
    for key, value in _mapping(raw, name).items():
        if type(key) is not int or key not in scores:
            raise ConfigError(f"{name} only accepts scores {sorted(scores)}")
        weights[key] = _number(value, f"{name}.{key}")
    if weights.keys() != scores:
        raise ConfigError(f"{name} must define weights for scores {sorted(scores)}")
    return weights


def _gate_settings(
    value: Any, name: str, defaults: GateSettings | None = None
) -> GateSettings:
    raw = _mapping(value, name)
    unknown = raw.keys() - {"C", "n_background", "w_seed", "w_pos", "w_neg"}
    if unknown:
        raise ConfigError(f"{name} contains unknown parameters: {', '.join(map(str, unknown))}")
    return GateSettings(
        C=_number(raw.get("C", defaults.C if defaults else None), f"{name}.C"),
        n_background=_integer(
            raw.get("n_background", defaults.n_background if defaults else None),
            f"{name}.n_background",
            0,
        ),
        w_seed=_number(raw.get("w_seed", defaults.w_seed if defaults else None), f"{name}.w_seed"),
        w_pos=_gate_weights(raw.get("w_pos", {}), f"{name}.w_pos", {4, 5}, defaults.w_pos if defaults else None),
        w_neg=_gate_weights(raw.get("w_neg", {}), f"{name}.w_neg", {1, 2}, defaults.w_neg if defaults else None),
    )


def _discovery_settings(value: Any) -> DiscoverySettings:
    raw = _mapping(value, "discovery")
    unknown = raw.keys() - {"papers_per_cluster", "rebuild_days", "adjacent_share"}
    if unknown:
        raise ConfigError(f"discovery contains unknown parameters: {', '.join(map(str, unknown))}")
    share = _number(raw.get("adjacent_share"), "discovery.adjacent_share", allow_zero=True)
    if share > 1:
        raise ConfigError("discovery.adjacent_share must be between 0 and 1")
    return DiscoverySettings(
        papers_per_cluster=_integer(raw.get("papers_per_cluster"), "discovery.papers_per_cluster", 10),
        rebuild_days=_integer(raw.get("rebuild_days"), "discovery.rebuild_days", 1),
        adjacent_share=share,
    )


def _quotas(value: Any, name: str, *, explore: bool = False) -> dict[str, int]:
    raw = _mapping(value, name)
    for venue in raw:
        if venue not in VENUES or (explore and venue == "arxiv"):
            raise ConfigError(f"Invalid venue ID in {name}: {venue!r}")
    return {venue: _integer(quota, f"{name}.{venue}", 0) for venue, quota in raw.items()}


def _decision_overrides(value: Any) -> dict[str, dict[str, DecisionType]]:
    values = _mapping(value, "decision_overrides")
    result = {}
    for event_id, entry in values.items():
        if not isinstance(event_id, str) or not re.fullmatch(rf"(?:{'|'.join(CONFERENCES)})-[0-9]{{4}}", event_id):
            raise ConfigError(f"Invalid venue id in decision_overrides: {event_id!r}")
        mapping = {}
        for label, tier in _mapping(entry, f"decision_overrides.{event_id}").items():
            _text(label, f"decision_overrides.{event_id} label")
            try:
                mapping[label] = DecisionType(tier)
            except ValueError as exc:
                raise ConfigError(f"Invalid decision_type for {event_id}: {tier!r}") from exc
        result[event_id] = mapping
    return result


def _environment(path: Path, *key_names: str) -> dict[str, str]:
    dotenv = dotenv_values(path, interpolate=False)
    keys = {*key_names, "OPENREVIEW_USERNAME", "OPENREVIEW_PASSWORD", "S2_API_KEY", "NCBI_API_KEY"}
    return {key: value for key in keys if (value := os.getenv(key, dotenv.get(key)))}


def load_openreview_credentials() -> dict[str, str]:
    return _environment(shared_paths().env_file)


def _merge_settings(defaults: dict, overrides: dict) -> dict:
    merged = defaults.copy()
    for key, value in overrides.items():
        previous = merged.get(key)
        if isinstance(previous, dict) and isinstance(value, dict):
            value = _merge_settings(previous, value)
        merged[key] = value
    return merged


def _user_overrides(paths: UserPaths) -> dict:
    try:
        _, overrides = _read_yaml(paths.user_settings)
    except ConfigError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            return {}
        raise
    return overrides


def _web_port(raw: dict) -> int:
    web = _mapping(raw.get("web"), "web")
    return _integer(web.get("port"), "web.port", 1, 65535)


def load_web_port(paths: UserPaths | None = None) -> int:
    _, raw = _read_yaml(RESOURCES / "settings.yaml")
    if paths is not None:
        raw = _merge_settings(raw, _user_overrides(paths))
    return _web_port(raw)


def load_settings(
    path: Traversable | str | None = None, *, dotenv_path: Path | str | None = None,
    credentials: bool = True, paths: UserPaths | None = None, shared_only: bool = False,
) -> Settings:
    """Load bundled defaults and user overrides, with optional provider credentials."""
    if path is None:
        path = RESOURCES / "settings.yaml"
    elif isinstance(path, str):
        path = Path(path)
    _, raw = _read_yaml(path)
    if not shared_only:
        raw = _merge_settings(raw, _user_overrides(paths or user_paths()))
    journals = _mapping(raw.get("journals"), "journals")
    _integer(journals.get("backfill_years"), "journals.backfill_years", 0)
    _mapping(journals.get("jmlr"), "journals.jmlr")
    natmi = _mapping(journals.get("natmi"), "journals.natmi")
    _text(natmi.get("issn"), "journals.natmi.issn")
    _strings(natmi.get("article_types"), "journals.natmi.article_types")

    embedding = _mapping(raw.get("embedding"), "embedding")
    if embedding.get("provider") not in ("google", "openai"):
        raise ConfigError("embedding.provider must be google or openai")
    _text(embedding.get("model"), "embedding.model")
    _integer(embedding.get("dimensions"), "embedding.dimensions", 1)
    if embedding["provider"] == "google":
        _text(embedding.get("task_type"), "embedding.task_type")
    embedding_key = _text(embedding.get("api_key_env"), "embedding.api_key_env")
    embedding_url = _text(embedding.setdefault("base_url_env", "EMBED_BASE_URL"), "embedding.base_url_env")
    embedding_model = _text(embedding.setdefault("model_env", "EMBED_MODEL"), "embedding.model_env")

    llm = _mapping(raw.get("llm"), "llm")
    llm.pop("model", None)
    llm_key = _text(llm.get("api_key_env"), "llm.api_key_env")
    llm_url = _text(llm.setdefault("base_url_env", "LLM_BASE_URL"), "llm.base_url_env")
    llm_model = _text(llm.setdefault("model_env", "LLM_MODEL"), "llm.model_env")
    reasoning = _mapping(llm.get("reasoning"), "llm.reasoning")
    _text(reasoning.get("effort"), "llm.reasoning.effort")
    _boolean(llm.get("store"), "llm.store")
    _integer(llm.get("invalid_output_retries"), "llm.invalid_output_retries", 0)
    if llm.get("training_cutoff") is not None:
        llm["training_cutoff"] = _date(llm["training_cutoff"], "llm.training_cutoff")

    pdf = _mapping(raw.get("pdf"), "pdf")

    env_path = Path(dotenv_path) if dotenv_path is not None else shared_paths().env_file
    env = (
        _environment(env_path, embedding_key, llm_key, embedding_url, llm_url, embedding_model, llm_model)
        if credentials else {}
    )
    if env.get(embedding_model):
        embedding["model"] = env[embedding_model]
    if model := env.get(llm_model, "").strip():
        llm["model"] = model
    return Settings(
        journals=journals,
        decision_overrides=_decision_overrides(raw.get("decision_overrides", {})),
        try_factor=_integer(raw.get("try_factor"), "try_factor", 1),
        arxiv_window_days=_integer(raw.get("arxiv_window_days"), "arxiv_window_days", 1),
        gate=_gate_settings(raw.get("gate"), "gate"),
        discovery=_discovery_settings(raw.get("discovery")),
        embedding=embedding,
        llm=llm,
        pdf=PDFSettings(
            timeout_seconds=_number(pdf.get("timeout_seconds"), "pdf.timeout_seconds"),
            max_bytes=_integer(pdf.get("max_bytes"), "pdf.max_bytes", 1),
        ),
        web_port=_web_port(raw),
        env=env,
    )
