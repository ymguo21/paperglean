"""What the reader already knows per topic, as theses, and how the Interest queue acts on it; pure functions.

A thesis is the claim a researcher would use to summarise a line of work in one sentence: a survey's section
heading, the point of a talk. Several papers a year are instances of one. Relevance and redundancy stay two
decisions: the gate and screening decide whether a paper belongs and is good enough, and the screening call also
names the thesis its main claim is an instance of and how it relates to what was shown before
(`paperglean/screen/theses.py`). These functions choose what it is compared with and what the label does.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from paperglean.store.records import Thesis

# How a paper relates to a topic's theses: it starts a thesis the reader does not have; it changes or sharpens what
# the reader believes about one (a limit or failure case, a mechanism, a result that unifies or clearly strengthens
# earlier ones); it is the same thesis for another model class, task, data assumption or proof technique; or it
# shows nothing beyond the papers already shown.
NEW, ADVANCE, VARIANT, REPEAT = "new", "advance", "variant", "repeat"
RELATIONS = (NEW, ADVANCE, VARIANT, REPEAT)
# Why a screening was withheld: a repeat, a variant over the thesis's limit in the window, or a thesis the reader
# has seen enough of.
WITHHELD = ("repeat", "limit", "seen_enough")
# Pseudo-count of new screenings a facet's saturation starts from, so a facet with few labelled screenings keeps
# most of its weight: one variant of one screening leaves 1 - 1/3 of it, ten of ten 1 - 10/12 (then the floor).
SATURATION_PRIOR = 2
# After resting, a facet returns at this share of its weight until a new thesis or an advance appears in it.
RETURN_WEIGHT = 0.5


def theses_to_send(known: Sequence[Thesis], facet_id: int | None, cap: int) -> list[Thesis]:
    """The theses a screening compares a candidate with: all of them when they fit in `cap`; otherwise the
    candidate's facet first, then the rest, each group by most cards and then most recently seen."""
    if len(known) <= cap:
        return sorted(known, key=lambda thesis: thesis.id)

    def order(thesis: Thesis) -> tuple:
        return (facet_id is None or thesis.facet_id != facet_id, -thesis.cards,
                -date.fromisoformat(thesis.last_seen).toordinal(), thesis.id)

    return sorted(sorted(known, key=order)[:cap], key=lambda thesis: thesis.id)


def withhold(relation: str | None, matched: Thesis | None, variants_in_window: int, variant_limit: int) -> str | None:
    """Why a screening placed under its queue's topic is withheld, or None when it is published.

    A repeat is withheld. A variant is withheld when the window already holds `variant_limit` published variants
    of its thesis. Anything but a new thesis is withheld when the reader has seen enough of its thesis. A new
    thesis, and an advance of a thesis the reader still follows, are always published.
    """
    if relation is None or relation == NEW or matched is None:
        return None
    if matched.seen_enough:
        return "seen_enough"
    if relation == REPEAT:
        return "repeat"
    if relation == VARIANT and variants_in_window >= variant_limit:
        return "limit"
    return None


def saturation(labels: Iterable[str], floor: float) -> float:
    """A facet's weight factor from the labels of its recent screenings: `1 - known / (labelled + prior)`, where
    known counts variants and repeats, never below `floor`."""
    labels = list(labels)
    known = sum(label in (VARIANT, REPEAT) for label in labels)
    return max(floor, 1 - known / (len(labels) + SATURATION_PRIOR))


def rest_factor(rested_on: date | None, today: date, rest_days: int, new_since_rest: bool) -> float:
    """1 for a facet the reader has not rested; 0 while it rests; then `RETURN_WEIGHT` until a new thesis or an
    advance appears in it after the rest began."""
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
            relation in (NEW, ADVANCE) and date.fromisoformat(day) >= rested_on for relation, day in facet_labels
        )
        states[facet] = FacetState(
            round(saturation((relation for relation, _ in facet_labels), floor), 3),
            rest_factor(rested_on, today, rest_days, new_since),
        )
    return states
