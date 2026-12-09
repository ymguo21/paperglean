"""Configure the Slots for a round and list eligible Explore papers by venue."""

import re
from collections import defaultdict
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from datetime import date
from itertools import chain

from paperglean.models import Bucket, Path, Status
from paperglean.pipeline.coverage import VenueFacts, edition_percentiles
from paperglean.profile import Profile
from paperglean.store.db import Database
from paperglean.sources import registry
from paperglean.venues import venue_id, venue_id_for


def slot_key(queue: str, queue_topic: str | None) -> str:
    return queue if queue_topic is None else f"{queue}/{queue_topic}"


@dataclass(frozen=True)
class RoundQuota:
    """The one queue an extra round fills instead of the profile's quotas (`daily --extra --quota`).

    An Interest quota applies to `topic`, or to each active topic when `topic` is None, as in the profile.
    """

    path: Path
    venue: str
    quota: int
    topic: str | None = None


_ROUND_QUOTA = re.compile(r"(interest|explore)\.([^=\s]+)=(\d+)")


def round_quota(value: str, topic: str | None, profile: Profile) -> RoundQuota:
    """Validate `--quota <interest|explore>.<venue>=N` and `--topic` against the venue registry and profile."""
    match = _ROUND_QUOTA.fullmatch(value)
    if match is None or int(match[3]) < 1:
        raise ValueError(f"--quota must be interest.<venue>=N or explore.<venue>=N with N >= 1, not {value!r}")
    path, venue, quota = Path(match[1]), match[2], int(match[3])
    spec = registry.get(venue)
    if spec is None:
        raise ValueError(f"Unknown venue in --quota: {venue!r}{registry.plugin_hint()}")
    if path == Path.EXPLORE:
        if spec.bucket == Bucket.FEED:
            raise ValueError(f"--quota explore.{venue}: {venue!r} is a daily feed, and feeds have no Explore queue")
        if topic is not None:
            raise ValueError("--topic applies only to an interest quota")
    else:
        active = [item.id for item in profile.active_topics]
        if not active:
            raise ValueError("--quota interest needs at least one active topic")
        if topic is not None and topic not in active:
            raise ValueError(f"--topic {topic!r} is not an active topic; active topics: {', '.join(active)}")
    return RoundQuota(path, venue, quota, topic)


def quota_queues(
    profile: Profile, only: RoundQuota | None = None,
) -> Iterator[tuple[Path, str, str, dict[str | None, int]]]:
    """Each queue's path, venue, name and quota per topic (None for Explore); `only` replaces the profile's."""
    if only is not None:
        if only.path == Path.INTEREST:
            topics = [only.topic] if only.topic else [topic.id for topic in profile.active_topics]
            yield Path.INTEREST, only.venue, f"interest.{only.venue}", dict.fromkeys(topics, only.quota)
        else:
            yield Path.EXPLORE, only.venue, f"explore.{only.venue}", {None: only.quota}
        return
    if profile.paths["interest"]:
        topics = [(topic.id, profile.topic_quota(topic)) for topic in profile.active_topics]
        for venue in (spec.id for spec in registry.venues()):
            quotas = {topic: quota[venue] for topic, quota in topics if quota.get(venue, 0) > 0}
            if quotas:
                yield Path.INTEREST, venue, f"interest.{venue}", quotas
    for venue, quota in explore_venues(profile).items():
        yield Path.EXPLORE, venue, f"explore.{venue}", {None: quota}


def explore_venues(profile: Profile, only: RoundQuota | None = None) -> dict[str, int]:
    """Explore Slots in the order of the profile's quotas, or the override Slot."""
    if only is not None:
        return {only.venue: only.quota} if only.path == Path.EXPLORE else {}
    if not profile.paths["explore"]:
        return {}
    return {venue: quota for venue, quota in profile.quotas["explore"].items() if quota > 0}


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
