"""Which unread Members the read stage screens first; pure functions.

Full mode reads unread Members slot by slot, up to `read.max_per_run`. `read_order` is the one place that decides the
order. Each candidate carries the attributes' estimates before reading (`Attribute.estimate`), so a later budget
mode can order by the same product as Select without changing anything else; full mode ignores them.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class ReadCandidate:
    """An unread Member: its topic and venue, its date, and the estimates the attributes could make before reading,
    by attribute name (`diversity`, `quality`, `interest`); an attribute that knows nothing is absent."""

    paper_id: int
    topic_id: str
    venue: str
    paper_date: date
    estimates: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ReadSlot:
    """An Interest slot the read stage reads for: its topic and venue, its quota (its turns per round) and how many
    unshown papers its Reserve holds."""

    topic_id: str
    venue: str
    quota: int
    reserve: int


def read_order(candidates: Sequence[ReadCandidate], slots: Sequence[ReadSlot]) -> list[ReadCandidate]:
    """Full mode: slot by slot, each slot's Members newest first (ties by paper id).

    The slots take turns in rounds. In a round a slot takes as many turns as its quota, one at a time: the first
    turn of every slot, then the second turn of the slots with a quota of two or more, and so on. Within a round the
    slots whose Reserve holds the fewest unshown papers go first, counting the papers already taken in earlier
    rounds; ties follow `slots` (the profile's order). A slot with no unread Member left is skipped. Candidates of a
    slot not in `slots` come last, newest first.
    """
    queues: dict[tuple[str, str], list[ReadCandidate]] = defaultdict(list)
    for item in sorted(candidates, key=lambda item: (-item.paper_date.toordinal(), item.paper_id)):
        queues[(item.topic_id, item.venue)].append(item)
    known = [slot for slot in slots if slot.quota > 0]
    held = {(slot.topic_id, slot.venue): slot.reserve for slot in known}
    position = {(slot.topic_id, slot.venue): index for index, slot in enumerate(known)}
    order: list[ReadCandidate] = []
    while any(queues[key] for key in held):
        ranked = sorted(known, key=lambda slot: (held[(slot.topic_id, slot.venue)], position[(slot.topic_id, slot.venue)]))
        for turn in range(max(slot.quota for slot in known)):
            for slot in ranked:
                key = (slot.topic_id, slot.venue)
                if turn < slot.quota and queues[key]:
                    order.append(queues[key].pop(0))
                    held[key] += 1
    rest = [item for key, items in queues.items() if key not in held for item in items]
    return order + sorted(rest, key=lambda item: (-item.paper_date.toordinal(), item.paper_id))
