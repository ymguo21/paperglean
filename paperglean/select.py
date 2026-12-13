"""Configure the Slots for a round and list eligible Explore papers by venue."""

import re
from collections import defaultdict
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from datetime import date
from itertools import chain

from paperglean.models import PUBLISHED, Bucket, Path, Status
from paperglean.pipeline.coverage import VenueFacts, edition_percentiles
from paperglean.profile import Profile
from paperglean.store.db import Database
from paperglean.sources import registry
from paperglean.sources.settings import explore_set_venues
from paperglean.venues import venue_id, venue_id_for


def slot_key(queue: str, queue_topic: str | None) -> str:
    return queue if queue_topic is None else f"{queue}/{queue_topic}"


@dataclass(frozen=True)
class RoundQuota:
    """The one queue an extra round fills instead of the profile's quotas (`daily --extra --quota`).

    `name` is the queue after its path: a daily feed id or `published` for Interest, an Explore set (one or more
    conference or journal ids joined by `+`) for Explore. An Interest quota applies to `topic`, or to each active topic when `topic` is None (for `published`, each
    one that lists published venues), and `published` picks from each topic's own venues, as in the profile.
    """

    path: Path
    name: str
    quota: int
    topic: str | None = None


_ROUND_QUOTA = re.compile(r"(interest|explore)\.([^=\s]+)=(\d+)")


def round_quota(value: str, topic: str | None, profile: Profile) -> RoundQuota:
    """Validate `--quota interest.<feed id|published>=N`, `--quota explore.<venue>=N` and `--topic` against the venue
    registry and profile."""
    match = _ROUND_QUOTA.fullmatch(value)
    if match is None or int(match[3]) < 1:
        raise ValueError(
            "--quota must be interest.published=N, interest.<feed id>=N (such as interest.arxiv=N) or "
            f"explore.<venue>[+<venue>...]=N with N >= 1, not {value!r}"
        )
    path, name, quota = Path(match[1]), match[2], int(match[3])
    spec = registry.get(name)
    if path == Path.EXPLORE:
        venues = explore_set_venues(name)
        if len(set(venues)) != len(venues):
            raise ValueError(f"--quota explore.{name} lists a venue twice")
        for venue in venues:
            found = registry.get(venue)
            if found is None:
                raise ValueError(f"Unknown venue in --quota: {venue!r}{registry.plugin_hint()}")
            if found.bucket == Bucket.FEED:
                raise ValueError(f"--quota explore.{name}: {venue!r} is a daily feed, and feeds have no Explore queue")
        if topic is not None:
            raise ValueError("--topic applies only to an interest quota")
        return RoundQuota(path, name, quota, topic)
    if name != PUBLISHED:
        if spec is None:
            raise ValueError(f"Unknown feed in --quota: {name!r}{registry.plugin_hint()}")
        if spec.bucket != Bucket.FEED:
            raise ValueError(
                f"--quota interest.{name}: Interest picks published papers from each topic's venues together, "
                f"so a round asks for interest.{PUBLISHED}=N"
            )
    active = [item.id for item in profile.active_topics]
    if not active:
        raise ValueError("--quota interest needs at least one active topic")
    if topic is not None and topic not in active:
        raise ValueError(f"--topic {topic!r} is not an active topic; active topics: {', '.join(active)}")
    if name == PUBLISHED:
        listed = [item.id for item in profile.active_topics if item.interest.venues]
        if topic is not None and topic not in listed:
            raise ValueError(f"--topic {topic!r} lists no venues in interest.{PUBLISHED}.venues")
        if not listed:
            raise ValueError(f"--quota interest.{PUBLISHED} needs an active topic with interest.{PUBLISHED}.venues")
    return RoundQuota(path, name, quota, topic)


def round_topics(profile: Profile, only: RoundQuota) -> list[str]:
    """The active topics an Interest round fills: `only.topic`, or each active topic (for `published`, each one that
    lists published venues)."""
    if only.topic is not None:
        return [only.topic]
    return [topic.id for topic in profile.active_topics if only.name != PUBLISHED or topic.interest.venues]


def quota_queues(
    profile: Profile, only: RoundQuota | None = None,
) -> Iterator[tuple[Path, str, str, dict[str | None, int]]]:
    """Each queue's path, name after the path, full name and quota per topic (None for Explore); `only` replaces the
    profile's.

    Interest queues are the daily feeds, in registry order, then `published`; Explore queues are the profile's Explore
    sets.
    """
    if only is not None:
        if only.path == Path.INTEREST:
            topics = round_topics(profile, only)
            yield Path.INTEREST, only.name, f"interest.{only.name}", dict.fromkeys(topics, only.quota)
        else:
            yield Path.EXPLORE, only.name, f"explore.{only.name}", {None: only.quota}
        return
    if profile.paths["interest"]:
        topics = [(topic.id, topic.interest.queues()) for topic in profile.active_topics]
        for name in (*(spec.id for spec in registry.feeds()), PUBLISHED):
            quotas = {topic: queues[name] for topic, queues in topics if name in queues}
            if quotas:
                yield Path.INTEREST, name, f"interest.{name}", quotas
    for venue, quota in explore_venues(profile).items():
        yield Path.EXPLORE, venue, f"explore.{venue}", {None: quota}


def profile_venues(profile: Profile) -> set[str]:
    """The conferences and journals the profile's quotas draw cards from: Explore sets' venues, and the published
    venues of active topics with a published count when the Interest path is on."""
    venues = set(explore_venue_ids(profile))
    if profile.paths["interest"]:
        venues.update(
            venue for topic in profile.active_topics if PUBLISHED in topic.interest.queues()
            for venue in topic.interest.venues
        )
    return venues


def explore_venues(profile: Profile, only: RoundQuota | None = None) -> dict[str, int]:
    """Explore Slots, one per Explore set, in the order of the profile's quotas, or the override Slot."""
    if only is not None:
        return {only.name: only.quota} if only.path == Path.EXPLORE else {}
    if not profile.paths["explore"]:
        return {}
    return {venue: quota for venue, quota in profile.quotas["explore"].items() if quota > 0}


def explore_venue_ids(profile: Profile, only: RoundQuota | None = None) -> list[str]:
    """The venue ids of the Explore Slots' sets, in order."""
    return [venue for name in explore_venues(profile, only) for venue in explore_set_venues(name)]


def venue_pool(db: Database) -> list[VenueFacts]:
    """Every paper's venue edition, rating and decision, by id: the pool that edition percentiles rank against."""
    return [
        VenueFacts(row["id"], venue_id_for(row["bucket"], row["venue"]), row["venue_year"],
                   row["rating_mean"], row["decision_type"])
        for row in db.venue_facts()
    ]


def explore_candidates(
    db: Database, venues: Collection[str], *, excluded: Collection[int], min_percentile: float,
    screened_through: date | None = None,
) -> dict[str, list[int]]:
    """Unscreened embedded non-Members at Explore venues, after feed age-out, by venue.

    A conference paper whose edition has in-venue signal (decision bands or ratings) qualifies at an edition
    percentile of `min_percentile` or more; every paper of an edition without signal, and every journal paper,
    qualifies. The map also includes eligible Explore screenings through `screened_through`.
    """
    screened = db.screened_paper_ids()
    percentiles = edition_percentiles(venue_pool(db))
    prior = db.explore_screened_paper_ids(screened_through) if screened_through is not None else set()
    unread = (paper for paper in db.iter_papers(status=Status.EMBEDDED) if paper.id not in screened)
    history = (db.get_paper(paper_id) for paper_id in sorted(prior))
    pools: dict[str, list[int]] = defaultdict(list)
    for paper in chain(unread, history):
        if paper is None or paper.id in excluded:
            continue
        venue = venue_id(paper)
        if venue not in venues or paper.bucket == Bucket.FEED:
            continue
        if paper.bucket == Bucket.CONFERENCE and percentiles.get(paper.id, 1.0) < min_percentile:
            continue
        pools[venue].append(paper.id)
    return pools
