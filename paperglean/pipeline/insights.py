"""What the reader knows per topic, and how the Interest queue acts on it; pure functions, no database.

Relevance and redundancy are two decisions: the gate and screening decide whether a paper belongs and is good
enough, and only then is it compared with the insights the reader already has. The comparison is a label the
screening call returns (`paperglean/screen/insights.py`); these functions choose what it is compared with and what
the label does.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from paperglean.store.records import Insight

# Labels a screening can give a paper against the known insights.
NEW, NEW_SETTING, REPEAT = "new", "new_setting", "repeat"
RELATIONS = (NEW, NEW_SETTING, REPEAT)
# Why a screening was withheld: its insight is known (`repeat`), the known insight already had its share of new
# settings in the window (`limit`), or the reader has seen enough of it (`seen_enough`).
WITHHELD = ("repeat", "limit", "seen_enough")
# Pseudo-count of new insights a facet's saturation starts from, so a facet with few labelled screenings keeps most of
# its weight: one repeat of one screening leaves 1 - 1/3 of it, ten of ten 1 - 10/12 (then the floor).
SATURATION_PRIOR = 2
# After resting, a facet returns at this share of its weight until a new insight appears in it.
RETURN_WEIGHT = 0.5


def insights_to_send(known: Sequence[Insight], facet_id: int | None, cap: int) -> list[Insight]:
    """The known insights a screening compares a candidate with: the candidate's facet first, then the rest, each
    group by most supporting cards, then most recently seen, then id; at most `cap`.

    A repeat almost always repeats an insight of its own facet, so those come first; beyond them the most
    supported and recent insights are the ones a reader most likely still has in mind.
    """
    def order(insight: Insight) -> tuple:
        return (insight.facet_id != facet_id or facet_id is None, -insight.support, _minus_date(insight.last_seen),
                insight.id)

    return sorted(known, key=order)[:cap]


def _minus_date(value: str) -> int:
    return -date.fromisoformat(value).toordinal()


def withhold(
    relation: str | None, matched: Insight | None, variants_in_window: int, variant_limit: int,
) -> str | None:
    """Why a screening placed under its queue's topic is withheld, or None when it is published.

    A repeat of a known insight is withheld. A known insight in a new setting is withheld when the reader has seen
    enough of that insight, or once the window already holds `variant_limit` such cards for it. A new insight is
    always published.
    """
    if relation is None or relation == NEW or matched is None:
        return None
    if relation == REPEAT:
        return "seen_enough" if matched.seen_enough else "repeat"
    if matched.seen_enough:
        return "seen_enough"
    if variants_in_window >= variant_limit:
        return "limit"
    return None


def saturation(labels: Iterable[str], floor: float) -> float:
    """A facet's weight factor from the labels of its recent screenings: `1 - repeats / (labelled + prior)`, where
    repeats count `repeat` and `new_setting`, never below `floor`."""
    labels = list(labels)
    known = sum(label in (REPEAT, NEW_SETTING) for label in labels)
    return max(floor, 1 - known / (len(labels) + SATURATION_PRIOR))


def rest_factor(rested_on: date | None, today: date, rest_days: int, new_since_rest: bool) -> float:
    """1 for a facet the reader has not rested; 0 while it rests; then `RETURN_WEIGHT` until a new insight
    appears in it after the rest began."""
    if rested_on is None or new_since_rest:
        return 1.0
    if today < rested_on + timedelta(days=rest_days):
        return 0.0
    return RETURN_WEIGHT


@dataclass(frozen=True)
class FacetState:
    """A facet's weight factor from saturation and rest, and the parts it comes from."""

    saturation: float
    rest: float

    @property
    def factor(self) -> float:
        return round(self.saturation * self.rest, 3)


def facet_states(
    facet_ids: Iterable[int], labels: Mapping[int, Sequence[tuple[str, str]]], rests: Mapping[int, date],
    today: date, *, floor: float, rest_days: int,
) -> dict[int, FacetState]:
    """Each facet's state from its labelled screenings (`labels`: (relation, run date) in the window) and the date
    the reader rested it, if any."""
    states = {}
    for facet in facet_ids:
        facet_labels = labels.get(facet, ())
        rested_on = rests.get(facet)
        new_since = rested_on is not None and any(
            relation == NEW and date.fromisoformat(day) >= rested_on for relation, day in facet_labels
        )
        states[facet] = FacetState(
            round(saturation((relation for relation, _ in facet_labels), floor), 3),
            rest_factor(rested_on, today, rest_days, new_since),
        )
    return states
