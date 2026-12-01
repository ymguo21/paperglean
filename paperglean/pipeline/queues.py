"""Open each queue slot's counters for a run and work out how many cards and tries each slot has left."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from paperglean.pipeline.state import CARRIED_COUNTERS, QueueStats
from paperglean.profile import Profile
from paperglean.select import RoundQuota, quota_queues, slot_key


def open_queues(
    profile: Profile, prior: Mapping[str, Mapping[str, Any]], only: RoundQuota | None = None,
) -> dict[str, QueueStats]:
    """Counters for every slot the profile's quotas define (or `only` does), carrying failures over from `prior`.

    `prior` is the `queues` entry of the day's previous run; slots this run does not fill are dropped.
    """
    queues = {}
    for _, _, queue, quotas in quota_queues(profile, only):
        for topic, quota in quotas.items():
            slot = slot_key(queue, topic)
            queues[slot] = QueueStats.open(quota, prior.get(slot))
    return queues


def carried_queues(stats: Any) -> dict[str, Mapping[str, Any]] | None:
    """The `queues` entry of an earlier run's statistics, or None when it is missing or malformed.

    Each slot must hold integer `screen_failed` and `permanent_extract_failed` counts, the ones a run carries over.
    """
    queues = stats.get("queues") if isinstance(stats, dict) else None
    if not isinstance(queues, dict):
        return None
    for entry in queues.values():
        if not isinstance(entry, dict) or any(type(entry.get(key)) is not int for key in CARRIED_COUNTERS):
            return None
    return queues


@dataclass(frozen=True)
class QueuePlan:
    """For each slot, the card count at which it stops (`targets`) and how many candidates it may try."""

    targets: dict[str, int]
    remaining: dict[str, int]


def plan_queues(queues: Mapping[str, QueueStats], try_factor: int, *, extra: bool) -> QueuePlan:
    """Targets and try budgets, from counters already refreshed with today's screenings.

    A daily run aims at each slot's quota and spends what is left of `quota * try_factor` after the day's
    screenings and failures; a slot that already has its cards gets no budget. An extra round aims at
    `quota` more cards than the slot has and gets a fresh `quota * try_factor` budget.
    """
    targets = {}
    remaining = {}
    for slot, entry in queues.items():
        if extra:
            targets[slot] = entry.cards + entry.quota
            remaining[slot] = entry.quota * try_factor
        else:
            targets[slot] = entry.quota
            used = entry.screened + entry.screen_failed + entry.extract_failed
            remaining[slot] = max(0, entry.quota * try_factor - used)
            if entry.cards >= targets[slot]:
                remaining[slot] = 0
    return QueuePlan(targets=targets, remaining=remaining)
