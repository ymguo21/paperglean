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


def _done(entry: QueueStats, target: int, adjacent_cap: int) -> bool:
    """A slot is done once it has its on-topic cards or this round's share of adjacent cards, or once its venue
    has run out of papers that belong to its topic today."""
    return entry.on_topic >= target or entry.adjacent >= adjacent_cap or entry.out_of_members


@dataclass(frozen=True)
class QueuePlan:
    """For each slot, the on-topic card count at which it stops (`targets`), how many candidates it may try,
    and the adjacent card count at which it stops too (`adjacent_caps`)."""

    targets: dict[str, int]
    remaining: dict[str, int]
    adjacent_caps: dict[str, int]

    def done(self, slot: str, entry: QueueStats) -> bool:
        """Whether the slot has reached its target or its adjacent cap, so it screens nothing more."""
        return _done(entry, self.targets[slot], self.adjacent_caps[slot])


def plan_queues(queues: Mapping[str, QueueStats], try_factor: int, *, extra: bool) -> QueuePlan:
    """Targets and try budgets, from counters already refreshed with today's screenings.

    Targets count on-topic cards (`QueueStats.on_topic`): an adjacent card, placed by screening under another
    topic or none, is still a card but does not fill the slot. A daily run aims at each slot's quota and spends
    what is left of `quota * try_factor` after the day's screenings and failures; a slot that is done gets no
    budget. An extra round aims at `quota` more on-topic cards than the slot has and gets a fresh
    `quota * try_factor` budget. Either way a slot also stops once the round has given it `quota` adjacent
    cards, so a round shows at most `2 * quota` cards per slot. A slot whose venue ran out of its topic's papers
    earlier in the day (`QueueStats.out_of_members`) is done and gets no budget in any round.
    """
    targets = {}
    remaining = {}
    adjacent_caps = {}
    for slot, entry in queues.items():
        if extra:
            targets[slot] = entry.on_topic + entry.quota
            adjacent_caps[slot] = entry.adjacent + entry.quota
            remaining[slot] = 0 if entry.out_of_members else entry.quota * try_factor
        else:
            targets[slot] = entry.quota
            adjacent_caps[slot] = entry.quota
            used = entry.screened + entry.screen_failed + entry.extract_failed
            remaining[slot] = max(0, entry.quota * try_factor - used)
            if _done(entry, targets[slot], adjacent_caps[slot]):
                remaining[slot] = 0
    return QueuePlan(targets=targets, remaining=remaining, adjacent_caps=adjacent_caps)
