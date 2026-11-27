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
from paperglean.papers.config import DEFAULT_PDF, ENV_KEYS, PDFSettings  # noqa: F401  (re-exported)
from paperglean.papers.plugins import declared_env
from paperglean.paths import RESOURCES, UserPaths, shared_paths, user_paths
from paperglean.sources import registry


# How PaperGlean talks to its providers. These are part of the software, not user settings:
# credentials and model names live in user/shared/.env under the variable names given here.
# Embedding providers, dimensions and provider options are user settings (`embedding` block).
EMBEDDING_SYSTEM = {
    "api_key_env": "EMBED_API_KEY",
    "model_env": "EMBED_MODEL",             # overrides embedding.model when set
    "base_url_env": "EMBED_BASE_URL",       # unset: the provider's default endpoint
}
LLM_SYSTEM = {
    "api_key_env": "LLM_API_KEY",
    "model_env": "LLM_MODEL",               # required for screening
    "base_url_env": "LLM_BASE_URL",         # unset: the backend's default endpoint (https://api.openai.com/v1)
    "store": False,                         # never ask the provider to keep requests
    "invalid_output_retries": 1,
}


MAX_EMBEDDING_DIMENSIONS = 16384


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
class IngestSettings:
    journal_backfill_years: int  # how far back a journal's first ingest reaches


@dataclass(frozen=True, kw_only=True)
class Settings:
    ingest: IngestSettings
    sources: dict[str, Mapping[str, Any]]  # validated per-venue options (`sources.<id>`)
    feeds: tuple[str, ...]  # feed ids every daily run collects, in order
    decision_overrides: dict[str, dict[str, DecisionType]]
    try_factor: int
    arxiv_window_days: int
    gate: GateSettings
    discovery: DiscoverySettings
    embedding: dict[str, Any]
    llm: dict[str, Any]
    screening: dict[str, Any]  # selected rubric and extra contribution profiles (`screening`)
    pdf: PDFSettings
    fetch_order: tuple[str, ...]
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


def _unknown_venue(kind: str, name: str, venue: Any) -> ConfigError:
    return ConfigError(f"Invalid {kind} in {name}: {venue!r}{registry.plugin_hint()}")


def _quotas(value: Any, name: str, *, explore: bool = False) -> dict[str, int]:
    raw = _mapping(value, name)
    for venue in raw:
        spec = registry.get(venue) if isinstance(venue, str) else None
        if spec is None:
            raise _unknown_venue("venue ID", name, venue)
        if explore and spec.bucket == Bucket.FEED:
            # Explore orders papers by an editorial signal (journal acceptance, conference tier); feeds have none.
            raise ConfigError(f"Invalid venue ID in {name}: {venue!r} is a daily feed, and feeds have no Explore queue")
    return {venue: _integer(quota, f"{name}.{venue}", 0) for venue, quota in raw.items()}


def _decision_overrides(value: Any) -> dict[str, dict[str, DecisionType]]:
    values = _mapping(value, "decision_overrides")
    conferences = {spec.id for spec in registry.conferences()}
    result = {}
    for event_id, entry in values.items():
        match = re.fullmatch(r"([a-z][a-z0-9_]*)-([0-9]{4})", event_id) if isinstance(event_id, str) else None
        if match is None or match[1] not in conferences:
            raise _unknown_venue("venue id", "decision_overrides", event_id)
        mapping = {}
        for label, tier in _mapping(entry, f"decision_overrides.{event_id}").items():
            _text(label, f"decision_overrides.{event_id} label")
            try:
                mapping[label] = DecisionType(tier)
            except ValueError as exc:
                raise ConfigError(f"Invalid decision_type for {event_id}: {tier!r}") from exc
        result[event_id] = mapping
    return result


def _fetch_order(value: Any) -> tuple[str, ...]:
    from paperglean.papers.fetchers import validate_order

    fulltext = _mapping(value, "fulltext")
    unknown = fulltext.keys() - {"order"}
    if unknown:
        raise ConfigError(f"fulltext contains unknown parameters: {', '.join(map(str, unknown))}")
    try:
        return validate_order(fulltext.get("order"))
    except ValueError as exc:
        raise ConfigError(f"fulltext.order: {exc}{registry.plugin_hint()}") from None


def _ingest_settings(value: Any) -> IngestSettings:
    raw = _mapping(value, "ingest")
    unknown = raw.keys() - {"journal_backfill_years"}
    if unknown:
        raise ConfigError(f"ingest contains unknown parameters: {', '.join(map(str, unknown))}")
    return IngestSettings(
        journal_backfill_years=_integer(raw.get("journal_backfill_years"), "ingest.journal_backfill_years", 0),
    )


def _sources(value: Any) -> dict[str, Mapping[str, Any]]:
    raw = _mapping(value if value is not None else {}, "sources")
    for venue_id in raw:
        if not isinstance(venue_id, str) or registry.get(venue_id) is None:
            raise _unknown_venue("venue id", "sources", venue_id)
    if "arxiv" in raw:
        raise ConfigError("sources.arxiv: set arXiv categories with arxiv_categories in profile.yaml")
    result = {}
    for spec in registry.venues():
        if spec.id not in raw and spec.options is None:
            continue
        try:
            result[spec.id] = spec.validate_options(raw.get(spec.id))
        except ValueError as exc:
            raise ConfigError(f"sources.{spec.id}: {exc}") from None
    return result


def _feeds(value: Any) -> tuple[str, ...]:
    """The enabled feeds: registered feed ids without duplicates; an empty list collects none."""
    registered = [spec.id for spec in registry.feeds()]
    choices = f"registered feeds: {', '.join(registered) or 'none'}"
    if not isinstance(value, list):
        raise ConfigError(f"feeds must be a list of feed ids ({choices}){registry.plugin_hint()}")
    for feed_id in value:
        if not isinstance(feed_id, str) or feed_id not in registered:
            raise ConfigError(f"Invalid feed id in feeds: {feed_id!r} ({choices}){registry.plugin_hint()}")
    if len(set(value)) != len(value):
        raise ConfigError(f"feeds lists a feed more than once: {', '.join(value)}")
    return tuple(value)


def _embedding_settings(value: Any) -> dict[str, Any]:
    """Validate the `embedding` block against the registered providers (plugins included)."""
    from paperglean.embed import registry as providers

    raw = _mapping(value, "embedding")
    unknown = raw.keys() - {"provider", "model", "dimensions", "options"}
    if unknown:
        raise ConfigError(
            f"embedding contains unknown parameters: {', '.join(map(str, unknown))} (keys and endpoints go in "
            f"user/shared/.env as {EMBEDDING_SYSTEM['api_key_env']} and {EMBEDDING_SYSTEM['base_url_env']}; "
            "provider options go under embedding.options.<provider>)"
        )
    name = raw.get("provider")
    provider = providers.get(name)
    if provider is None:
        raise ConfigError(
            f"embedding.provider must be one of {', '.join(providers.names())} (got {name!r})"
            f"{registry.plugin_hint()}"
        )
    options = _mapping(raw.get("options") if raw.get("options") is not None else {}, "embedding.options")
    validated = {}
    for other in options:
        if providers.get(other) is None:
            raise ConfigError(
                f"Unknown embedding provider in embedding.options: {other!r} (registered: "
                f"{', '.join(providers.names())}){registry.plugin_hint()}"
            )
    for other in {*options, provider.name}:
        try:
            validated[other] = providers.get(other).validate_options(options.get(other))
        except ValueError as exc:
            raise ConfigError(f"embedding.options.{other}: {exc}") from None
    return {
        "provider": provider.name,
        "model": _text(raw.get("model"), "embedding.model"),
        "dimensions": _integer(raw.get("dimensions"), "embedding.dimensions", 1, MAX_EMBEDDING_DIMENSIONS),
        "options": validated[provider.name],
        **EMBEDDING_SYSTEM,
    }


def _embedding_space(embedding: dict[str, Any]) -> str:
    from paperglean.embed import registry as providers

    return providers.get(embedding["provider"]).space(embedding["model"], embedding["options"])


def _llm_backend(raw: dict) -> dict[str, Any]:
    """Validate `llm.backend` and `llm.options` against the registered LLM backends (plugins included)."""
    from paperglean.llm import registry as backends

    name = raw.get("backend")
    backend = backends.get(name)
    if backend is None:
        raise ConfigError(
            f"llm.backend must be one of {', '.join(backends.names())} (got {name!r}){registry.plugin_hint()}"
        )
    options = _mapping(raw.get("options") if raw.get("options") is not None else {}, "llm.options")
    for other in options:
        if backends.get(other) is None:
            raise ConfigError(
                f"Unknown LLM backend in llm.options: {other!r} (registered: {', '.join(backends.names())})"
                f"{registry.plugin_hint()}"
            )
    validated = {}
    for other in {*options, backend.name}:
        try:
            validated[other] = backends.get(other).validate_options(options.get(other))
        except ValueError as exc:
            raise ConfigError(f"llm.options.{other}: {exc}") from None
    return {"backend": backend.name, "options": validated[backend.name]}


def _screening_settings(value: Any) -> dict[str, Any]:
    """Validate the `screening` block against the registered rubrics and contribution profiles."""
    from paperglean.screen import rubrics

    raw = _mapping(value, "screening")
    unknown = raw.keys() - {"rubric", "profiles"}
    if unknown:
        raise ConfigError(f"screening contains unknown parameters: {', '.join(sorted(map(str, unknown)))}")
    name = raw.get("rubric")
    if rubrics.get(name) is None:
        raise ConfigError(
            f"screening.rubric must be one of {', '.join(rubrics.names())} (got {name!r}){registry.plugin_hint()}"
        )
    profiles = _strings(raw.get("profiles") if raw.get("profiles") is not None else [], "screening.profiles")
    try:
        rubrics.select(name, profiles)
    except ValueError as exc:
        raise ConfigError(f"screening.profiles: {exc}{registry.plugin_hint()}") from None
    return {"rubric": name, "profiles": profiles}


def _environment(path: Path, *key_names: str) -> dict[str, str]:
    """Read the named keys, the paper tools' keys and every variable a loaded plugin declares.

    A variable set in the process environment wins over the same name in the .env file.
    """
    dotenv = dotenv_values(path, interpolate=False)
    keys = {*key_names, *ENV_KEYS, *declared_env()}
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
        user = paths or user_paths()
        overrides = _user_overrides(user)
        if "journals" in overrides:
            raise ConfigError(
                f"{user.user_settings} uses the old `journals:` block. Upgrade it with "
                "`uv run python oneoff/migrate_settings.py` (preview) and then `--apply`"
            )
        raw = _merge_settings(raw, overrides)
    ingest = _ingest_settings(raw.get("ingest"))
    sources = _sources(raw.get("sources"))

    embedding = _embedding_settings(raw.get("embedding"))
    embedding_key, embedding_url, embedding_model = (
        EMBEDDING_SYSTEM["api_key_env"], EMBEDDING_SYSTEM["base_url_env"], EMBEDDING_SYSTEM["model_env"],
    )

    user_llm = _mapping(raw.get("llm"), "llm")
    reasoning = dict(_mapping(user_llm.get("reasoning"), "llm.reasoning"))
    _text(reasoning.get("effort"), "llm.reasoning.effort")
    cutoff = user_llm.get("training_cutoff")
    llm = {
        **_llm_backend(user_llm),
        "reasoning": reasoning,
        "training_cutoff": None if cutoff is None else _date(cutoff, "llm.training_cutoff"),
        **LLM_SYSTEM,
    }
    llm_key, llm_url, llm_model = LLM_SYSTEM["api_key_env"], LLM_SYSTEM["base_url_env"], LLM_SYSTEM["model_env"]

    env_path = Path(dotenv_path) if dotenv_path is not None else shared_paths().env_file
    env = (
        _environment(env_path, embedding_key, llm_key, embedding_url, llm_url, embedding_model, llm_model)
        if credentials else {}
    )
    if env.get(embedding_model):
        embedding["model"] = env[embedding_model]
    embedding["space"] = _embedding_space(embedding)
    if model := env.get(llm_model, "").strip():
        llm["model"] = model
    return Settings(
        ingest=ingest,
        sources=sources,
        feeds=_feeds(raw.get("feeds")),
        decision_overrides=_decision_overrides(raw.get("decision_overrides", {})),
        try_factor=_integer(raw.get("try_factor"), "try_factor", 1),
        arxiv_window_days=_integer(raw.get("arxiv_window_days"), "arxiv_window_days", 1),
        gate=_gate_settings(raw.get("gate"), "gate"),
        discovery=_discovery_settings(raw.get("discovery")),
        embedding=embedding,
        llm=llm,
        screening=_screening_settings(raw.get("screening")),
        pdf=DEFAULT_PDF,
        fetch_order=_fetch_order(raw.get("fulltext")),
        web_port=_web_port(raw),
        env=env,
    )
