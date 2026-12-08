"""The read stage's choice: which unread Members to screen this run (the screening loop is in `paperglean/daily.py`).

An unread Member is a Member of an active topic, embedded, never screened, and published at a venue where the topic
has an Interest quota (a paper at any other venue could never become a card). A feed paper must be inside
`arxiv_window_days`; older ones age out as before. Every Member is read once: a run reads unread Members slot by slot
(`read_order`), up to `read.max_per_run` over all topics, and the rest wait for the next run. `unread_counts` counts
what the next run would find, for `paperglean status`.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

from paperglean.config import Settings
from paperglean.membership import group_members, load_models, membership_probabilities, profile_seed_ids
from paperglean.models import Bucket, Paper, Status
from paperglean.pipeline.reading import ReadCandidate, ReadSlot, read_order
from paperglean.profile import Profile
from paperglean.select import RoundQuota
from paperglean.sources import registry
from paperglean.store.db import Database
from paperglean.venues import venue_id

# Each active topic's Members: paper id -> membership probability.
Members = dict[str, dict[int, float]]


def _window_start(settings: Settings, run_date: date) -> date:
    return run_date - timedelta(days=settings.arxiv_window_days)


def _too_old(paper: Paper, window_start: date) -> bool:
    """Whether a feed paper is older than `arxiv_window_days` (`_window_start`): the read stage ages it out."""
    return paper.bucket == Bucket.FEED and paper.paper_date < window_start


def age_out_feed_papers(db: Database, settings: Settings, run_date: date, *, skip: set[int]) -> None:
    """Mark embedded feed papers older than `arxiv_window_days` as aged out, except the papers in `skip`."""
    window_start = _window_start(settings, run_date)
    aged_out = {}
    for paper in db.iter_papers(status=Status.EMBEDDED):
        if paper.id in skip or not _too_old(paper, window_start):
            continue
        venue = venue_id(paper)
        spec = registry.get(venue) if venue is not None else None
        aged_out[paper.id] = f"outside the {spec.name if spec else 'feed'} window"
    with db.transaction():
        for paper_id, detail in aged_out.items():
            db.set_status(paper_id, Status.AGED_OUT, detail)


def _readable(paper: Paper, run_date: date) -> bool:
    return paper.status == Status.EMBEDDED and not (paper.bucket == Bucket.FEED and paper.paper_date > run_date)


def unread_members(
    db: Database, profile: Profile, members: Members, run_date: date, *, only: RoundQuota | None = None,
) -> dict[str, list[tuple[Paper, str]]]:
    """Each active topic's unread Members as (paper, venue id), in no particular order.

    `only` (an extra round's one queue) limits them to its venue and topic: none for an Explore queue.
    """
    screened = db.screened_paper_ids()
    result: dict[str, list[tuple[Paper, str]]] = {}
    for topic in profile.active_topics:
        venues = set(_quotas(profile, topic.id, only))
        found = []
        for paper_id in members.get(topic.id, {}):
            if paper_id in screened:
                continue
            paper = db.get_paper(paper_id)
            if paper is None or not _readable(paper, run_date):
                continue
            venue = venue_id(paper)
            if venue in venues:
                found.append((paper, venue))
        result[topic.id] = found
    return result


def placed_topic(profile: Profile, topic_id: str | None, venue: str) -> str | None:
    """The topic a Screening placed a paper under, when it may decide the paper's topic: an active topic with an
    Interest quota at the paper's venue (any other could never show it). None otherwise."""
    active = {topic.id: topic for topic in profile.active_topics}
    if topic_id not in active or profile.topic_quota(active[topic_id]).get(venue, 0) <= 0:
        return None
    return topic_id


def placed_topics(db: Database, profile: Profile) -> dict[int, str]:
    """Each read paper's topic, when its Screening may decide it (`placed_topic`): the topic `find_members` prefers
    for it among those that accept it."""
    return {
        paper_id: topic_id for paper_id, (placed, venue) in db.reserve_placements().items()
        if (topic_id := placed_topic(profile, placed, venue)) is not None
    }


def unread_counts(
    db: Database, settings: Settings, profile: Profile, gate_dir: Path, run_date: date,
) -> dict[str, int] | None:
    """Each active topic's unread Members as the next daily run's read stage would count them on `run_date`.

    The Members come from the Membership Models the last run trained (`gate_dir`), grouped as `find_members` groups
    them; nothing is trained, embedded or fetched, and the LLM is not called. Feed papers the run would age out first
    are not counted. A topic without a model is left out; None when the Interest path is off or no model was trained
    in the current embedding space.
    """
    if not profile.paths["interest"]:
        return None
    models = load_models(gate_dir)
    if models is None or models.embedding_model != settings.embedding.space:
        return None
    models = replace(models, seed_ids=profile_seed_ids(db, profile))
    found = group_members(membership_probabilities(db, settings, models), models.topics, placed_topics(db, profile))
    window_start = _window_start(settings, run_date)
    return {
        topic_id: sum(not _too_old(paper, window_start) for paper, _ in entries)
        for topic_id, entries in unread_members(db, profile, found, run_date).items() if topic_id in models.topics
    }


def _quotas(profile: Profile, topic_id: str, only: RoundQuota | None) -> dict[str, int]:
    """Venue: quota of a topic's Interest slots this round, in the profile's order; an extra round's one queue
    (`only`) replaces the profile's quotas, as it does for the slots."""
    if only is not None:
        return {only.venue: only.quota} if only.path == "interest" and only.topic in (None, topic_id) else {}
    topic = next(item for item in profile.active_topics if item.id == topic_id)
    return {venue: count for venue, count in profile.topic_quota(topic).items() if count > 0}


def read_slots(db: Database, profile: Profile, *, only: RoundQuota | None = None) -> list[ReadSlot]:
    """The round's Interest slots in the profile's order (topics, then each topic's venues), with their quotas and
    the unshown papers in their Reserves."""
    held = db.reserve_slot_sizes()
    return [
        ReadSlot(topic.id, venue, quota, held.get((topic.id, venue), 0))
        for topic in profile.active_topics for venue, quota in _quotas(profile, topic.id, only).items()
    ]


def reading_list(
    unread: Mapping[str, Sequence[tuple[Paper, str]]], limit: int, slots: Sequence[ReadSlot] = (),
) -> list[ReadCandidate]:
    """The unread Members to screen this run: every topic's, in `read_order` over `slots`, cut at `limit`."""
    candidates = [
        ReadCandidate(paper.id, topic_id, venue, paper.paper_date)
        for topic_id, entries in unread.items() for paper, venue in entries
    ]
    return read_order(candidates, slots)[:limit]
