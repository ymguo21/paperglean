"""Which unread Members the read stage screens first; pure functions.

Full mode reads every unread Member, newest first, up to `read.max_per_run`. `read_order` is the one place that
decides the order. Each candidate carries the attributes' estimates before reading (`Attribute.estimate`), so a
later budget mode can order by the same product as Select without changing anything else; full mode ignores them.
"""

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


def read_order(candidates: Sequence[ReadCandidate]) -> list[ReadCandidate]:
    """Full mode: newest first, ties by paper id."""
    return sorted(candidates, key=lambda item: (-item.paper_date.toordinal(), item.paper_id))
