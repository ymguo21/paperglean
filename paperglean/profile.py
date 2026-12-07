"""Load the user's interests and validate topic-level gate overrides.

The profile is its own file, hashed for screenings, so it is validated here with the shared
validators of `paperglean.settings` rather than as settings sections.
"""

import re
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from paperglean.gate_settings import GateSettings, gate_settings
from paperglean.models import Path as ReadingPath
from paperglean.papers.refs import is_arxiv_id, unversioned
from paperglean.settings import (
    ConfigError, boolean, integer, iso_date, known_keys, mapping, read_yaml, strings, text,
)
from paperglean.sources.builtin import ARXIV_CATEGORY
from paperglean.sources.settings import venue_quotas

MIN_TOPIC_SEEDS = 5
_ID = r"[A-Za-z0-9][A-Za-z0-9_-]*"


@dataclass(frozen=True, kw_only=True)
class DeclaredFacet:
    """A sub-area a topic declares, anchored by its own seeds (see `paperglean/facets.py`)."""

    id: str
    name: str
    description: str
    seeds: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class Topic:
    id: str
    name: str
    description: str
    # Every seed of the topic: those of its declared facets, in order, then those listed under the topic itself.
    seeds: tuple[str, ...]
    quota: dict[str, int] | None
    active: bool
    gate: GateSettings
    facets: tuple[DeclaredFacet, ...] = ()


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

    def topic_quota(self, topic: Topic) -> dict[str, int]:
        return self.quotas["interest"] if topic.quota is None else topic.quota


OUTPUT_LANGUAGES = {"en": "English", "zh": "Simplified Chinese"}


def _language(value: object) -> str:
    if value not in OUTPUT_LANGUAGES:
        raise ConfigError("output_language must be en or zh")
    return value


def _seeds(
    raw: object, name: str, *, required: bool, unique_refs: set[tuple[str, str]] | None = None,
) -> tuple[str, ...]:
    """Validate a seed list; `unique_refs` carries the seeds already seen in the same topic across lists."""
    if not isinstance(raw, list):
        raise ConfigError(f"{name} must be a list of arxiv: or title: references")
    seeds = []
    unique_refs = set() if unique_refs is None else unique_refs
    for entry in raw:
        if isinstance(entry, dict) and len(entry) == 1:
            kind, reference = next(iter(entry.items()))
        else:
            kind, _, reference = text(entry, name).partition(":")
        if kind not in ("arxiv", "title"):
            raise ConfigError(f"{name} entries must start with arxiv: or title:")
        reference = text(reference, name).strip()
        if kind == "arxiv" and not is_arxiv_id(reference):
            raise ConfigError(f"Invalid arXiv ID in {name}: {reference}")
        canonical = unversioned(reference) if kind == "arxiv" else reference.casefold()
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


def _topic_seeds(
    entry: dict, topic_id: str, *, required: bool,
) -> tuple[tuple[str, ...], tuple[DeclaredFacet, ...]]:
    """A topic's declared facets and all its seeds: each facet's in order, then the topic's own `seeds`.

    A seed may appear once per topic, in one facet or under the topic. The minimum applies to the union.
    """
    raw = entry.get("facets", [])
    if not isinstance(raw, list):
        raise ConfigError(f"{topic_id}.facets must be a list of facets with id, name, description and seeds")
    unique_refs: set[tuple[str, str]] = set()
    facets, seen = [], set()
    for value in raw:
        facet = mapping(value, f"{topic_id}.facets entry")
        known_keys(facet, f"{topic_id}.facets entry", {"id", "name", "description", "seeds"})
        facet_id = text(facet.get("id"), f"{topic_id}.facets.id")
        if not re.fullmatch(_ID, facet_id):
            raise ConfigError(f"Invalid facet id in {topic_id}: {facet_id}")
        if facet_id in seen:
            raise ConfigError(f"Duplicate facet id in {topic_id}: {facet_id}")
        seen.add(facet_id)
        name = f"{topic_id}.facets.{facet_id}"
        seeds = _seeds(facet.get("seeds", []), f"{name}.seeds", required=False, unique_refs=unique_refs)
        if not seeds:
            raise ConfigError(f"{name}.seeds must list at least one seed")
        facets.append(DeclaredFacet(
            id=facet_id, name=text(facet.get("name"), f"{name}.name"),
            description=text(facet.get("description"), f"{name}.description").strip(), seeds=seeds,
        ))
    own = _seeds(entry.get("seeds", []), f"{topic_id}.seeds", required=False, unique_refs=unique_refs)
    seeds = tuple(seed for facet in facets for seed in facet.seeds) + own
    if required and len(seeds) < MIN_TOPIC_SEEDS:
        where = f"{topic_id}.seeds and {topic_id}.facets together require" if facets else f"{topic_id}.seeds requires"
        raise ConfigError(f"{where} at least {MIN_TOPIC_SEEDS} seeds for an active topic (found {len(seeds)})")
    return seeds, tuple(facets)


def load_profile(path: Path | str, gate_defaults: GateSettings) -> Profile:
    """Validate the profile and hash the original bytes for screenings."""
    content, raw = read_yaml(Path(path))
    path_data = mapping(raw.get("paths", {}), "paths")
    if path_data.keys() - set(ReadingPath):
        raise ConfigError("paths may only define interest and explore")
    paths = {
        path.value: boolean(path_data.get(path, True), f"paths.{path}") for path in ReadingPath
    }
    if not any(paths.values()):
        raise ConfigError("paths must enable at least one path")

    topic_data = raw.get("topics", [])
    if not isinstance(topic_data, list):
        raise ConfigError("topics must be a list")
    topics = []
    seen = set()
    for value in topic_data:
        entry = mapping(value, "topic")
        topic_id = text(entry.get("id"), "topic.id")
        if not re.fullmatch(_ID, topic_id):
            raise ConfigError(f"Invalid topic id: {topic_id}")
        if topic_id in seen:
            raise ConfigError(f"Duplicate topic id: {topic_id}")
        seen.add(topic_id)
        active = boolean(entry.get("active", True), f"{topic_id}.active")
        seeds, facets = _topic_seeds(entry, topic_id, required=active and paths["interest"])
        topics.append(
            Topic(
                id=topic_id,
                name=text(entry.get("name"), f"{topic_id}.name"),
                description=text(entry.get("description"), f"{topic_id}.description").strip(),
                seeds=seeds,
                quota=venue_quotas(entry["quota"], f"{topic_id}.quota") if "quota" in entry else None,
                active=active,
                gate=gate_settings(entry.get("gate", {}), f"{topic_id}.gate", gate_defaults),
                facets=facets,
            )
        )
    if paths["interest"] and not any(topic.active for topic in topics):
        raise ConfigError("The interest path requires at least one active topic")

    prefs = mapping(raw.get("quality_preferences"), "quality_preferences")
    updated_at = raw.get("updated_at")
    updated_by = raw.get("updated_by")
    if updated_by is not None and updated_by not in ("user", "agent"):
        raise ConfigError("updated_by must be user or agent")
    schedule = mapping(raw.get("schedule", {}), "schedule")
    daily_at = text(schedule.get("daily_at", "09:00"), "schedule.daily_at")
    if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", daily_at):
        raise ConfigError("schedule.daily_at must be in 24-hour HH:MM format")
    timezone = text(schedule.get("timezone", "America/Los_Angeles"), "schedule.timezone")
    try:
        ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ConfigError("schedule.timezone must be an IANA time zone") from exc
    categories = strings(raw.get("arxiv_categories", ["cs.LG", "cs.AI", "stat.ML"]), "arxiv_categories")
    if not categories or len(set(categories)) != len(categories) or any(
        not ARXIV_CATEGORY.fullmatch(category) for category in categories
    ):
        raise ConfigError("arxiv_categories must contain distinct arXiv category codes")
    quota_data = mapping(raw.get("quotas", {}), "quotas")
    if quota_data.keys() - set(ReadingPath):
        raise ConfigError("quotas may only define interest and explore")
    profile = Profile(
        version=integer(raw.get("version", 1), "version", 1),
        updated_at=iso_date(updated_at, "updated_at") if updated_at is not None else None,
        updated_by=updated_by,
        output_language=_language(raw.get("output_language")),
        schedule=Schedule(daily_at=daily_at, timezone=timezone),
        arxiv_categories=categories,
        paths=paths,
        quotas={
            path.value: venue_quotas(quota_data.get(path, {}), f"quotas.{path}", explore=path == ReadingPath.EXPLORE)
            for path in ReadingPath
        },
        tau_q=integer(raw.get("tau_q", 3), "tau_q", 1, 5),
        topics=tuple(topics),
        negative_constraints=strings(raw.get("negative_constraints"), "negative_constraints"),
        quality_preferences=QualityPreferences(
            prefer=strings(prefs.get("prefer"), "quality_preferences.prefer"),
            avoid=strings(prefs.get("avoid"), "quality_preferences.avoid"),
        ),
        hash=sha256(content).hexdigest(),
    )
    if paths["interest"] and not any(any(profile.topic_quota(topic).values()) for topic in profile.active_topics):
        raise ConfigError("The interest path requires at least one positive quota across active topics")
    if paths["explore"] and not any(profile.quotas["explore"].values()):
        raise ConfigError("The explore path requires at least one positive quota")
    return profile


def load_draft_topic(path: Path | str, gate_defaults: GateSettings) -> Topic:
    """Validate a draft topic for a pool preview: one topic entry in `profile.yaml`'s format, with `id`, `name`,
    `description` and `facets` and/or `seeds`, given alone or as the only entry of a `topics` list."""
    _, raw = read_yaml(Path(path))
    if isinstance(raw, dict) and "topics" in raw:
        topics = raw["topics"]
        if not isinstance(topics, list) or len(topics) != 1:
            raise ConfigError("A draft lists exactly one topic")
        raw = topics[0]
    entry = mapping(raw, "draft topic")
    topic_id = text(entry.get("id", "draft"), "topic.id")
    if not re.fullmatch(_ID, topic_id):
        raise ConfigError(f"Invalid topic id: {topic_id}")
    seeds, facets = _topic_seeds(entry, topic_id, required=False)
    if not seeds:
        raise ConfigError(f"{topic_id} needs at least one seed in its facets or seeds")
    return Topic(
        id=topic_id, name=text(entry.get("name", topic_id), f"{topic_id}.name"),
        description=str(entry.get("description", "")).strip(), seeds=seeds, quota=None, active=True,
        gate=gate_settings(entry.get("gate", {}), f"{topic_id}.gate", gate_defaults), facets=facets,
    )
