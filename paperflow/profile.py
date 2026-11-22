"""Load the user's interests and validate topic-level gate overrides."""

import re
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from paperflow.config import (
    ConfigError,
    GateSettings,
    _boolean,
    _date,
    _gate_settings,
    _integer,
    _mapping,
    _number,
    _quotas,
    _read_yaml,
    _strings,
    _text,
)
from paperflow.models import Path as ReadingPath

_ARXIV_ID = re.compile(r"(?:[0-9]{4}\.[0-9]{4,5}|[A-Za-z.-]+/[0-9]{7})(?:v[0-9]+)?")
MIN_TOPIC_SEEDS = 5


@dataclass(frozen=True, kw_only=True)
class Topic:
    id: str
    name: str
    description: str
    seeds: tuple[str, ...]
    weight: float
    active: bool
    gate: GateSettings


@dataclass(frozen=True, kw_only=True)
class QualityPreferences:
    prefer: tuple[str, ...]
    avoid: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class Schedule:
    daily_at: str
    timezone: str


@dataclass(frozen=True, kw_only=True)
class Profile:
    version: int
    updated_at: date | None
    updated_by: str | None
    output_language: str
    schedule: Schedule
    arxiv_categories: tuple[str, ...]
    paths: dict[str, bool]
    quotas: dict[str, dict[str, int]]
    tau_q: int
    topics: tuple[Topic, ...]
    negative_constraints: tuple[str, ...]
    quality_preferences: QualityPreferences
    hash: str

    @property
    def active_topics(self) -> tuple[Topic, ...]:
        return tuple(topic for topic in self.topics if topic.active)


OUTPUT_LANGUAGES = {"en": "English", "zh": "Simplified Chinese"}


def _language(value: object) -> str:
    if value not in OUTPUT_LANGUAGES:
        raise ConfigError("output_language must be en or zh")
    return value


def _seeds(raw: object, name: str, *, required: bool) -> tuple[str, ...]:
    if not isinstance(raw, list):
        raise ConfigError(f"{name} must be a list of arxiv: or title: references")
    seeds = []
    unique_refs = set()
    for entry in raw:
        if isinstance(entry, dict) and len(entry) == 1:
            kind, reference = next(iter(entry.items()))
        else:
            kind, _, reference = _text(entry, name).partition(":")
        if kind not in ("arxiv", "title"):
            raise ConfigError(f"{name} entries must start with arxiv: or title:")
        reference = _text(reference, name).strip()
        if kind == "arxiv" and not _ARXIV_ID.fullmatch(reference):
            raise ConfigError(f"Invalid arXiv ID in {name}: {reference}")
        canonical = re.sub(r"v[0-9]+$", "", reference) if kind == "arxiv" else reference.casefold()
        key = kind, canonical
        if key in unique_refs:
            raise ConfigError(f"Duplicate seed in {name}: {reference}")
        unique_refs.add(key)
        seeds.append(f"arxiv:{reference}" if kind == "arxiv" else f"title: {reference}")
    if required and len(seeds) < MIN_TOPIC_SEEDS:
        raise ConfigError(
            f"{name} requires at least {MIN_TOPIC_SEEDS} seeds for an active topic (found {len(seeds)})"
        )
    return tuple(seeds)


def load_profile(path: Path | str, gate_defaults: GateSettings) -> Profile:
    """Validate the profile and hash the original bytes for screenings."""
    content, raw = _read_yaml(Path(path))
    path_data = _mapping(raw.get("paths", {}), "paths")
    if path_data.keys() - set(ReadingPath):
        raise ConfigError("paths may only define interest and explore")
    paths = {
        path.value: _boolean(path_data.get(path, True), f"paths.{path}") for path in ReadingPath
    }
    if not any(paths.values()):
        raise ConfigError("paths must enable at least one path")

    topic_data = raw.get("topics", [])
    if not isinstance(topic_data, list):
        raise ConfigError("topics must be a list")
    topics = []
    seen = set()
    for value in topic_data:
        entry = _mapping(value, "topic")
        topic_id = _text(entry.get("id"), "topic.id")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", topic_id):
            raise ConfigError(f"Invalid topic id: {topic_id}")
        if topic_id in seen:
            raise ConfigError(f"Duplicate topic id: {topic_id}")
        seen.add(topic_id)
        active = _boolean(entry.get("active", True), f"{topic_id}.active")
        topics.append(
            Topic(
                id=topic_id,
                name=_text(entry.get("name"), f"{topic_id}.name"),
                description=_text(entry.get("description"), f"{topic_id}.description").strip(),
                seeds=_seeds(
                    entry.get("seeds", []), f"{topic_id}.seeds",
                    required=active and paths["interest"],
                ),
                weight=_number(entry.get("weight", 1.0), f"{topic_id}.weight", allow_zero=True),
                active=active,
                gate=_gate_settings(entry.get("gate", {}), f"{topic_id}.gate", gate_defaults),
            )
        )
    if paths["interest"] and not any(topic.active for topic in topics):
        raise ConfigError("The interest path requires at least one active topic")

    prefs = _mapping(raw.get("quality_preferences"), "quality_preferences")
    updated_at = raw.get("updated_at")
    updated_by = raw.get("updated_by")
    if updated_by is not None and updated_by not in ("user", "agent"):
        raise ConfigError("updated_by must be user or agent")
    schedule = _mapping(raw.get("schedule", {}), "schedule")
    daily_at = _text(schedule.get("daily_at", "09:00"), "schedule.daily_at")
    if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", daily_at):
        raise ConfigError("schedule.daily_at must be in 24-hour HH:MM format")
    timezone = _text(schedule.get("timezone", "America/Los_Angeles"), "schedule.timezone")
    try:
        ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ConfigError("schedule.timezone must be an IANA time zone") from exc
    categories = _strings(raw.get("arxiv_categories", ["cs.LG", "cs.AI", "stat.ML"]), "arxiv_categories")
    if not categories or len(set(categories)) != len(categories) or any(
        not re.fullmatch(r"[a-z][a-z-]*(?:\.[A-Z]{2})?", category) for category in categories
    ):
        raise ConfigError("arxiv_categories must contain distinct arXiv category codes")
    defaults = {
        "interest": {"arxiv": 5, "journal": 5, "conference": 10},
        "explore": {"journal": 5, "conference": 5},
    }
    quota_data = _mapping(raw.get("quotas", defaults), "quotas")
    if quota_data.keys() != defaults.keys():
        raise ConfigError("quotas must define interest and explore")
    quotas = {path: _quotas(quota_data[path], f"quotas.{path}", tuple(defaults[path])) for path in defaults}
    if not any(quota for path, buckets in quotas.items() if paths[path] for quota in buckets.values()):
        raise ConfigError("The enabled paths must have at least one positive quota")
    return Profile(
        version=_integer(raw.get("version", 1), "version", 1),
        updated_at=_date(updated_at, "updated_at") if updated_at is not None else None,
        updated_by=updated_by,
        output_language=_language(raw.get("output_language")),
        schedule=Schedule(daily_at=daily_at, timezone=timezone),
        arxiv_categories=categories,
        paths=paths,
        quotas=quotas,
        tau_q=_integer(raw.get("tau_q", 3), "tau_q", 1, 5),
        topics=tuple(topics),
        negative_constraints=_strings(raw.get("negative_constraints"), "negative_constraints"),
        quality_preferences=QualityPreferences(
            prefer=_strings(prefs.get("prefer"), "quality_preferences.prefer"),
            avoid=_strings(prefs.get("avoid"), "quality_preferences.avoid"),
        ),
        hash=sha256(content).hexdigest(),
    )
