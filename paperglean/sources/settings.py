"""Settings sections for venues and feeds: `ingest`, `sources`, `decision_overrides`, `arxiv_window_days`.

A reader's feeds and arXiv categories are in profile.yaml (`paperglean.profile`).

Venue ids are checked against the venue registry, so plugins must be loaded first.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from paperglean.models import Bucket, DecisionType
from paperglean.settings import ConfigError, Section, integer, mapping, register, retire, text
from paperglean.sources import registry


@dataclass(frozen=True, kw_only=True)
class IngestSettings:
    journal_backfill_years: int  # how far back a journal's first ingest reaches


def _unknown_venue(kind: str, name: str, venue: Any) -> ConfigError:
    return ConfigError(f"Invalid {kind} in {name}: {venue!r}{registry.plugin_hint()}")


VENUE_SET = "+"  # joins the venues of one Interest or Explore set, as in `jmlr+icml`


def venue_set_venues(name: str) -> tuple[str, ...]:
    """The venue ids of an Interest or Explore set, from its name (`colt`, `jmlr+icml`)."""
    return tuple(name.split(VENUE_SET))


def explore_sets(value: Any, name: str) -> dict[str, int]:
    """Validate Explore quotas: sets of conference or journal ids joined by `+`, each with its cards a day.

    Returns each set's name, written without spaces (`jmlr+icml`), with its count. A venue belongs to one set at most.
    """
    raw = mapping(value, name)
    sets: dict[str, int] = {}
    owner: dict[str, str] = {}
    for key, count in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ConfigError(f"Invalid Explore set in {name}: {key!r}")
        venues = [part.strip() for part in key.split(VENUE_SET)]
        label = VENUE_SET.join(venues)
        for venue in venues:
            spec = registry.get(venue)
            if spec is None:
                raise _unknown_venue("venue ID", f"{name}.{label}", venue)
            if spec.bucket == Bucket.FEED:
                # Explore orders papers by an editorial signal (journal acceptance, conference tier); feeds have none.
                raise ConfigError(
                    f"Invalid venue ID in {name}.{label}: {venue!r} is a daily feed, and feeds have no Explore queue"
                )
            if venue in owner:
                where = "twice in that set" if owner[venue] == label else f"in both {owner[venue]} and {label}"
                raise ConfigError(f"{name}: {venue} is listed {where}; a venue belongs to one Explore set at most")
            owner[venue] = label
        sets[label] = integer(count, f"{name}.{label}", 0)
    return sets


def _ingest(raw: dict) -> IngestSettings:
    return IngestSettings(
        journal_backfill_years=integer(raw.get("journal_backfill_years"), "ingest.journal_backfill_years", 0),
    )


def _sources(value: Any) -> dict[str, Mapping[str, Any]]:
    """Validated per-venue options (`sources.<id>`), by venue id, for every venue that has options."""
    raw = mapping(value if value is not None else {}, "sources")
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


def feed_ids(value: Any, name: str) -> tuple[str, ...]:
    """A reader's feeds: registered feed ids without duplicates; an empty list collects none."""
    registered = [spec.id for spec in registry.feeds()]
    choices = f"registered feeds: {', '.join(registered) or 'none'}"
    if not isinstance(value, list):
        raise ConfigError(f"{name} must be a list of feed ids ({choices}){registry.plugin_hint()}")
    for feed_id in value:
        if not isinstance(feed_id, str) or feed_id not in registered:
            raise ConfigError(f"Invalid feed id in {name}: {feed_id!r} ({choices}){registry.plugin_hint()}")
    if len(set(value)) != len(value):
        raise ConfigError(f"{name} lists a feed more than once: {', '.join(value)}")
    return tuple(value)


def _decision_overrides(value: Any) -> dict[str, dict[str, DecisionType]]:
    """Decision labels mapped to tiers, by conference or journal venue (`<venue>`) or edition (`<venue>-<year>`)."""
    values = mapping(value, "decision_overrides")
    venues = {spec.id for spec in (*registry.conferences(), *registry.journals())}
    result = {}
    for event_id, entry in values.items():
        match = re.fullmatch(r"([a-z][a-z0-9_]*)(-[0-9]{4})?", event_id) if isinstance(event_id, str) else None
        if match is None or match[1] not in venues:
            raise _unknown_venue("venue id", "decision_overrides", event_id)
        labels = {}
        for label, tier in mapping(entry, f"decision_overrides.{event_id}").items():
            text(label, f"decision_overrides.{event_id} label")
            try:
                labels[label] = DecisionType(tier)
            except ValueError as exc:
                raise ConfigError(f"Invalid decision_type for {event_id}: {tier!r}") from exc
        result[event_id] = labels
    return result


def edition_overrides(
    overrides: Mapping[str, Mapping[str, DecisionType]], venue: str, year: int | None,
) -> dict[str, DecisionType]:
    """The labels that apply to one edition: the venue's (`<venue>`), with the edition's (`<venue>-<year>`) replacing
    the same labels."""
    labels = dict(overrides.get(venue, {}))
    if year is not None:
        labels.update(overrides.get(f"{venue}-{year}", {}))
    return labels


retire("journals", (
    "{file} uses the old `journals:` block. Upgrade it with "
    "`uv run python oneoff/migrate_settings.py` (preview) and then `--apply`"
))
register(Section("ingest", _ingest, keys=("journal_backfill_years",)))
register(Section("sources", _sources))
retire("feeds", (
    "{file} sets `feeds`, which moved to profile.yaml: list the reader's feeds there, as in `feeds: [arxiv]`"
))
register(Section("decision_overrides", _decision_overrides, missing={}))
# Days a feed paper (arXiv or another feed) stays eligible.
register(Section("arxiv_window_days", lambda value: integer(value, "arxiv_window_days", 1)))
