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
from paperglean.sources.settings import VENUE_SET, explore_sets, feed_ids, venue_set_venues

MIN_TOPIC_SEEDS = 5
INTEREST_EXAMPLE = "interest: {arxiv: 1, jmlr: 2, iclr+icml+neurips: 3}"


def _quality_floor(value: object) -> float:
    """`tau_q`: the lowest Quality (1 to 5, halves allowed such as 3.5) a paper may have to become a card."""
    floor = number(value, "tau_q")
    if not 1 <= floor <= 5:
        raise ConfigError("tau_q must be a number from 1 to 5")
    return floor


@dataclass(frozen=True, kw_only=True)
class InterestQuota:
    """A topic's Interest cards a day (`interest` in the profile).

    `counts` maps each queue to its cards, in the profile's order: a daily feed by its id (`arxiv`), or a conference,
    journal, or set of conferences and journals joined with `+` (`jmlr`, `icml+colt`). Each source belongs to one
    queue at most, and a queue never fills another's shortfall.
    """

    counts: Mapping[str, int] = field(default_factory=dict)

    def queues(self) -> dict[str, int]:
        """The queues with a positive count, in the profile's order."""
        return {name: count for name, count in self.counts.items() if count > 0}

    def venues_of(self, queue: str) -> frozenset[str]:
        """The venue ids a queue picks from: one feed or venue, or every venue in a `+` set."""
        return frozenset(venue_set_venues(queue))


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
    """What the researcher prefers and avoids in the papers of one contribution profile."""

    prefer: tuple[str, ...] = ()
    avoid: tuple[str, ...] = ()


NO_PREFERENCES = QualityPreferences()
PREFERENCES_EXAMPLE = "quality_preferences: {ml: {prefer: [...], avoid: [...]}, ai4bio: {prefer: [...], avoid: [...]}}"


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
    feeds: tuple[str, ...]  # the feeds the reader's daily runs collect, in order
    arxiv_categories: tuple[str, ...]  # the `arxiv` feed's categories; empty when it is not listed
    paths: dict[str, bool]
    # `explore`: cards a day per Explore set, named by its venues joined with `+` (`colt`, `jmlr+icml`); Interest
    # counts are each topic's `interest`
    quotas: dict[str, dict[str, int]]
    tau_q: float  # the Quality floor, 1 to 5
    topics: tuple[Topic, ...]
    negative_constraints: tuple[str, ...]
    quality_preferences: Mapping[str, QualityPreferences]  # by contribution profile id
    hash: str

    @property
    def active_topics(self) -> tuple[Topic, ...]:
        return tuple(topic for topic in self.topics if topic.active)

    def preferences_for(self, profile_id: str) -> QualityPreferences:
        """The Prefer and Avoid lists of one contribution profile; empty lists when the profile sets none."""
        return self.quality_preferences.get(profile_id, NO_PREFERENCES)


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


def _quality_preferences(value: object) -> dict[str, QualityPreferences]:
    """`quality_preferences`: a `prefer` and an `avoid` list under each contribution profile id."""
    raw = mapping(value, "quality_preferences")
    if raw.keys() & {"prefer", "avoid"}:
        raise ConfigError(
            "quality_preferences is grouped by contribution profile: put prefer and avoid under each profile id, "
            f"for example {PREFERENCES_EXAMPLE}"
        )
    found = {}
    for profile_id, entry in raw.items():
        if not isinstance(profile_id, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", profile_id):
            raise ConfigError(f"quality_preferences: {profile_id!r} is not a contribution profile id")
        lists = mapping(entry, f"quality_preferences.{profile_id}")
        if unknown := lists.keys() - {"prefer", "avoid"}:
            raise ConfigError(
                f"quality_preferences.{profile_id} may only define prefer and avoid (got {', '.join(map(str, unknown))})"
            )
        found[profile_id] = QualityPreferences(
            prefer=strings(lists.get("prefer"), f"quality_preferences.{profile_id}.prefer"),
            avoid=strings(lists.get("avoid"), f"quality_preferences.{profile_id}.avoid"),
        )
    return found


def _interest(value: object, name: str) -> InterestQuota:
    """A topic's `interest`: cards a day per daily feed id, conference, journal, or `+`-joined venue set."""
    raw = mapping(value, name)
    counts: dict[str, int] = {}
    owner: dict[str, str] = {}
    for key, entry in raw.items():
        if key == PUBLISHED:
            raise ConfigError(
                f"{name}.{PUBLISHED} is replaced by venue counts and `{VENUE_SET}` sets, for example {INTEREST_EXAMPLE}"
            )
        if not isinstance(key, str) or not key.strip():
            raise ConfigError(f"Invalid source or venue set in {name}: {key!r}")
        venues = [part.strip() for part in key.split(VENUE_SET)]
        label = VENUE_SET.join(venues)
        for venue in venues:
            spec = registry.get(venue)
            if spec is None:
                raise ConfigError(f"Invalid venue or feed ID in {name}.{label}: {venue!r}{registry.plugin_hint()}")
            if len(venues) > 1 and spec.bucket == Bucket.FEED:
                raise ConfigError(
                    f"{name}.{label}: {venue!r} is a daily feed; give it its own count instead of joining it with "
                    f"`{VENUE_SET}`"
                )
            if venue in owner:
                where = "twice in that set" if owner[venue] == label else f"in both {owner[venue]} and {label}"
                raise ConfigError(f"{name}: {venue} is listed {where}; each source belongs to one Interest queue at most")
            owner[venue] = label
        counts[label] = integer(entry, f"{name}.{label}", 0)
    return InterestQuota(counts=counts)


def _topic_interest(entry: dict, topic_id: str, *, required: bool) -> InterestQuota:
    """A topic's validated `interest`; an active topic must set it while the Interest path is on."""
    if "quota" in entry:
        raise ConfigError(
            f"{topic_id}.quota is replaced by {topic_id}.interest: daily feeds keep a count each, and conferences and "
            f"journals take counts per venue or `{VENUE_SET}` set, for example {INTEREST_EXAMPLE}"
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
    if "feeds" not in raw:
        raise ConfigError("feeds is required: list the daily feeds to collect, as in `feeds: [arxiv]` ([] for none)")
    feeds = feed_ids(raw["feeds"], "feeds")
    categories: tuple[str, ...] = ()
    if "arxiv" in feeds:
        if "arxiv_categories" not in raw:
            raise ConfigError("arxiv_categories is required when feeds lists arxiv, as in "
                              "`arxiv_categories: [cs.LG, cs.AI, stat.ML]`")
        categories = strings(raw["arxiv_categories"], "arxiv_categories")
        if not categories or len(set(categories)) != len(categories) or any(
            not ARXIV_CATEGORY.fullmatch(category) for category in categories
        ):
            raise ConfigError("arxiv_categories must contain distinct arXiv category codes")
    elif "arxiv_categories" in raw:
        raise ConfigError("arxiv_categories is set, but feeds does not list arxiv")
    registered_feeds = {spec.id for spec in registry.feeds()}
    for topic in topics:
        if topic.active and paths["interest"] and (unlisted := [
            name for name in topic.interest.queues() if name in registered_feeds and name not in feeds
        ]):
            raise ConfigError(
                f"{topic.id}.interest counts {', '.join(unlisted)}, which feeds does not list; add it to feeds or "
                "remove the count"
            )
    quota_data = mapping(raw.get("quotas", {}), "quotas")
    if ReadingPath.INTEREST in quota_data:
        raise ConfigError(
            "quotas.interest is replaced by each active topic's own `interest`: daily feeds keep a count each, and "
            f"conferences and journals take counts per venue or `{VENUE_SET}` set, for example {INTEREST_EXAMPLE}"
        )
    if quota_data.keys() - {ReadingPath.EXPLORE}:
        raise ConfigError("quotas may only define explore")
    profile = Profile(
        version=integer(raw.get("version", 1), "version", 1),
        updated_at=iso_date(updated_at, "updated_at") if updated_at is not None else None,
        updated_by=updated_by,
        output_language=_language(raw.get("output_language")),
        schedule=Schedule(daily_at=daily_at, timezone=timezone),
        feeds=feeds,
        arxiv_categories=categories,
        paths=paths,
        quotas={"explore": explore_sets(quota_data.get(ReadingPath.EXPLORE, {}), "quotas.explore")},
        tau_q=_quality_floor(raw.get("tau_q", 3)),
        topics=tuple(topics),
        negative_constraints=strings(raw.get("negative_constraints"), "negative_constraints"),
        quality_preferences=_quality_preferences(raw.get("quality_preferences")),
        hash=sha256(content).hexdigest(),
    )
    if paths["interest"] and not any(topic.interest.queues() for topic in profile.active_topics):
        raise ConfigError("The interest path requires at least one positive quota in active topics' interest")
    if paths["explore"] and not any(profile.quotas["explore"].values()):
        raise ConfigError("The explore path requires at least one positive quota")
    return profile
