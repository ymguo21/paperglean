"""Load the user's interests and validate topic-level gate overrides.

The profile is its own file, hashed for screenings, so it is validated here with the shared
validators of `paperglean.settings` rather than as settings sections.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from paperglean.gate_settings import GateSettings, gate_settings
from paperglean.models import PUBLISHED, Bucket, Path as ReadingPath
from paperglean.papers.refs import is_arxiv_id, is_doi, unversioned
from paperglean.settings import ConfigError, boolean, integer, iso_date, mapping, number, read_yaml, strings, text
from paperglean.sources import registry
from paperglean.sources.builtin import ARXIV_CATEGORY
from paperglean.sources.settings import venue_quotas

MIN_TOPIC_SEEDS = 5
INTEREST_EXAMPLE = "interest: {arxiv: 1, published: {count: 3, venues: [iclr, icml, neurips]}}"


def _quality_floor(value: object) -> float:
    """`tau_q`: the lowest Quality (1 to 5, halves allowed such as 3.5) a paper may have to become a card."""
    floor = number(value, "tau_q")
    if not 1 <= floor <= 5:
        raise ConfigError("tau_q must be a number from 1 to 5")
    return floor


@dataclass(frozen=True, kw_only=True)
class InterestQuota:
    """A topic's Interest cards a day (`interest` in the profile).

    `counts` maps each queue to its cards, in the profile's order: a daily feed by its id (`arxiv`), each picked on its
    own, and `published`, picked from all of `venues` (the topic's conferences and journals) together, with no share
    per venue. A queue never fills another's shortfall.
    """

    counts: Mapping[str, int] = field(default_factory=dict)
    venues: tuple[str, ...] = ()

    def queues(self) -> dict[str, int]:
        """The queues with a positive count, in the profile's order."""
        return {name: count for name, count in self.counts.items() if count > 0}

    def venues_of(self, queue: str) -> frozenset[str]:
        """The venue ids a queue picks from: the published venues, or the feed itself."""
        return frozenset(self.venues) if queue == PUBLISHED else frozenset({queue})


@dataclass(frozen=True, kw_only=True)
class Topic:
    id: str
    name: str
    description: str
    seeds: tuple[str, ...]
    active: bool
    gate: GateSettings
    interest: InterestQuota = field(default_factory=InterestQuota)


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
    quotas: dict[str, dict[str, int]]  # `explore`: cards a day per venue (Interest counts are each topic's `interest`)
    tau_q: float  # the Quality floor, 1 to 5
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
        raise ConfigError(f"{name} must be a list of arxiv:, doi: or title: references")
    seeds = []
    unique_refs = set()
    for entry in raw:
        if isinstance(entry, dict) and len(entry) == 1:
            kind, reference = next(iter(entry.items()))
        else:
            kind, _, reference = text(entry, name).partition(":")
        if kind not in ("arxiv", "doi", "title"):
            raise ConfigError(f"{name} entries must start with arxiv:, doi: or title:")
        reference = text(reference, name).strip()
        if kind == "arxiv" and not is_arxiv_id(reference):
            raise ConfigError(f"Invalid arXiv ID in {name}: {reference}")
        if kind == "doi" and not is_doi(reference):
            raise ConfigError(f"Invalid DOI in {name}: {reference}")
        canonical = unversioned(reference) if kind == "arxiv" else reference.casefold()
        key = kind, canonical
        if key in unique_refs:
            raise ConfigError(f"Duplicate seed in {name}: {reference}")
        unique_refs.add(key)
        seeds.append(f"title: {reference}" if kind == "title" else f"{kind}:{reference}")
    if required and len(seeds) < MIN_TOPIC_SEEDS:
        raise ConfigError(
            f"{name} requires at least {MIN_TOPIC_SEEDS} seeds for an active topic (found {len(seeds)})"
        )
    return tuple(seeds)


def _published_venues(value: object, name: str) -> tuple[str, ...]:
    """The conference and journal ids `published` picks from, in the profile's order."""
    if not isinstance(value, list):
        raise ConfigError(f"{name} must be a list of conference or journal ids")
    for venue in value:
        spec = registry.get(venue) if isinstance(venue, str) else None
        if spec is None:
            raise ConfigError(f"Invalid venue ID in {name}: {venue!r}{registry.plugin_hint()}")
        if spec.bucket == Bucket.FEED:
            raise ConfigError(f"{name}: {venue!r} is a daily feed; give it its own count beside {PUBLISHED}")
    if len(set(value)) != len(value):
        raise ConfigError(f"{name} lists a venue more than once")
    return tuple(value)


def _interest(value: object, name: str) -> InterestQuota:
    """A topic's `interest`: cards a day per daily feed id, and `published: {count, venues}`."""
    raw = mapping(value, name)
    counts: dict[str, int] = {}
    venues: tuple[str, ...] = ()
    for key, entry in raw.items():
        if key == PUBLISHED:
            published = mapping(entry, f"{name}.{PUBLISHED}")
            if unknown := published.keys() - {"count", "venues"}:
                raise ConfigError(
                    f"{name}.{PUBLISHED} may only define count and venues (got {', '.join(map(str, unknown))})"
                )
            counts[PUBLISHED] = integer(published.get("count"), f"{name}.{PUBLISHED}.count", 0)
            venues = _published_venues(published.get("venues", []), f"{name}.{PUBLISHED}.venues")
            if counts[PUBLISHED] and not venues:
                raise ConfigError(f"{name}.{PUBLISHED}.venues must list the conferences or journals to pick from")
            continue
        spec = registry.get(key) if isinstance(key, str) else None
        if spec is None:
            raise ConfigError(f"Invalid feed ID in {name}: {key!r}{registry.plugin_hint()}")
        if spec.bucket != Bucket.FEED:
            raise ConfigError(f"{name}.{key}: {key} is a {spec.kind}; list it in {name}.{PUBLISHED}.venues")
        counts[key] = integer(entry, f"{name}.{key}", 0)
    return InterestQuota(counts=counts, venues=venues)


def _topic_interest(entry: dict, topic_id: str, *, required: bool) -> InterestQuota:
    """A topic's validated `interest`; an active topic must set it while the Interest path is on."""
    if "quota" in entry:
        raise ConfigError(
            f"{topic_id}.quota is replaced by {topic_id}.interest: daily feeds keep a count each, and conferences and "
            f"journals share one published count, for example {INTEREST_EXAMPLE}"
        )
    if "interest" in entry:
        return _interest(entry["interest"], f"{topic_id}.interest")
    if required:
        raise ConfigError(f"{topic_id}.interest is required for an active topic: for example {INTEREST_EXAMPLE}")
    return InterestQuota()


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
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", topic_id):
            raise ConfigError(f"Invalid topic id: {topic_id}")
        if topic_id in seen:
            raise ConfigError(f"Duplicate topic id: {topic_id}")
        seen.add(topic_id)
        active = boolean(entry.get("active", True), f"{topic_id}.active")
        topics.append(
            Topic(
                id=topic_id,
                name=text(entry.get("name"), f"{topic_id}.name"),
                description=text(entry.get("description"), f"{topic_id}.description").strip(),
                seeds=_seeds(
                    entry.get("seeds", []), f"{topic_id}.seeds",
                    required=active and paths["interest"],
                ),
                active=active,
                gate=gate_settings(entry.get("gate", {}), f"{topic_id}.gate", gate_defaults),
                interest=_topic_interest(entry, topic_id, required=active and paths["interest"]),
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
    if ReadingPath.INTEREST in quota_data:
        raise ConfigError(
            "quotas.interest is replaced by each active topic's own `interest`: daily feeds keep a count each, and "
            f"conferences and journals share one published count, for example {INTEREST_EXAMPLE}"
        )
    if quota_data.keys() - {ReadingPath.EXPLORE}:
        raise ConfigError("quotas may only define explore")
    profile = Profile(
        version=integer(raw.get("version", 1), "version", 1),
        updated_at=iso_date(updated_at, "updated_at") if updated_at is not None else None,
        updated_by=updated_by,
        output_language=_language(raw.get("output_language")),
        schedule=Schedule(daily_at=daily_at, timezone=timezone),
        arxiv_categories=categories,
        paths=paths,
        quotas={"explore": venue_quotas(quota_data.get(ReadingPath.EXPLORE, {}), "quotas.explore", explore=True)},
        tau_q=_quality_floor(raw.get("tau_q", 3)),
        topics=tuple(topics),
        negative_constraints=strings(raw.get("negative_constraints"), "negative_constraints"),
        quality_preferences=QualityPreferences(
            prefer=strings(prefs.get("prefer"), "quality_preferences.prefer"),
            avoid=strings(prefs.get("avoid"), "quality_preferences.avoid"),
        ),
        hash=sha256(content).hexdigest(),
    )
    if paths["interest"] and not any(topic.interest.queues() for topic in profile.active_topics):
        raise ConfigError("The interest path requires at least one positive quota in active topics' interest")
    if paths["explore"] and not any(profile.quotas["explore"].values()):
        raise ConfigError("The explore path requires at least one positive quota")
    return profile
