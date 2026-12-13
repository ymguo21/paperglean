"""The unread Members the Interest loop chooses from (the loop itself is in `paperglean/daily.py`).

An unread Member is a Member of an active topic, embedded, never screened, and at a venue one of the topic's Interest
queues picks from: a daily feed, conference, journal, or `+`-joined venue set with a positive count (a paper at any
other venue could never become a card). A feed paper must be inside `arxiv_window_days`; older ones age
out as before. Every Member is screened at most once. `unread_counts` counts what the next run would find, for
`paperglean status`.
"""

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import NamedTuple

from paperglean.config import Settings
from paperglean.membership import group_members, load_models, membership_probabilities, profile_seed_ids
from paperglean.models import PUBLISHED, Bucket, Paper, Status
from paperglean.profile import Profile
from paperglean.select import RoundQuota, round_topics
from paperglean.sources import registry
from paperglean.sources.settings import VENUE_SET
from paperglean.store.db import Database
from paperglean.venues import venue_id, venue_id_for

# Each active topic's Members: paper id -> membership probability.
Members = dict[str, dict[int, float]]


class InterestQueue(NamedTuple):
    """One of a topic's Interest queues in a round: its cards and the venue ids it picks from."""

    quota: int
    venues: frozenset[str]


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
        venues = set().union(*(queue.venues for queue in interest_queues(profile, topic.id, only).values()))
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


def placed_topic(profile: Profile, topic_id: str | None, venue: str | None) -> str | None:
    """The topic a Screening placed a paper under, when it may decide the paper's topic: an active topic whose Interest
    queues pick from the paper's venue (any other could never show it). None otherwise."""
    if topic_id not in {topic.id for topic in profile.active_topics}:
        return None
    if not any(venue in queue.venues for queue in interest_queues(profile, topic_id).values()):
        return None
    return topic_id


def screened_venue(queue: str, bucket: str | None, venue: str | None) -> str | None:
    """The venue a Screening's paper was picked at: its queue's (`interest.arxiv`, `explore.iclr`), or the paper's own
    for a venue set (`interest.icml+colt`, `explore.jmlr+icml`) or an earlier `interest.published` row."""
    name = queue.split(".", 1)[-1]
    return venue_id_for(bucket, venue) if name == PUBLISHED or VENUE_SET in name else name


def placed_topics(db: Database, profile: Profile) -> dict[int, str]:
    """Each screened Interest paper's topic, when its Screening may decide it (`placed_topic`): the topic
    `find_members` prefers for it among those that accept it."""
    return {
        paper_id: topic_id for paper_id, (placed, queue, bucket, venue) in db.interest_placements().items()
        if (topic_id := placed_topic(profile, placed, screened_venue(queue, bucket, venue))) is not None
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


def interest_queues(profile: Profile, topic_id: str, only: RoundQuota | None = None) -> dict[str, InterestQueue]:
    """A topic's Interest queues this round, by name (a feed id, venue id, or `+` venue set) in the profile's order;
    an extra round's one queue (`only`) replaces the profile's quotas, as it does for the slots."""
    topic = next(item for item in profile.active_topics if item.id == topic_id)
    if only is None:
        counts = topic.interest.queues()
    elif only.path == "interest" and topic_id in round_topics(profile, only):
        counts = {only.name: only.quota}
    else:
        counts = {}
    return {name: InterestQueue(count, topic.interest.venues_of(name)) for name, count in counts.items()}
