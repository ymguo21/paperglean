"""Select: fill each Interest slot from its topic's Reserve, one card at a time, by the product of three attributes.

For each topic, the slots that still need cards take turns at the highest-scoring eligible paper of their venue's
Reserve: `score = combine(Diversity factor, Quality factor, Interest factor)` (`paperglean/pipeline/scoring.py`).
After each card, n grows for that card's Diversity label, across all of the topic's slots. Never selected: a paper
that is no longer a Member of the topic, with a negative-constraint hit, without a Quality, or with Quality under
the profile's floor (`tau_q`). Nothing comes from outside the Reserve: a slot with no eligible paper stays empty
and records why.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from paperglean.attributes import Attributes, Label, RunContext
from paperglean.pipeline import scoring

# Why a slot stayed empty.
RESERVE_EMPTY = "reserve_empty"  # no screened Member of the topic at the slot's venue waits in the Reserve
ALL_EXCLUDED = "all_excluded"  # every one is excluded (Quality under the floor, a negative-constraint hit, no Quality)
RAN_OUT = "ran_out"  # the round took every eligible one and the slot still needs more


@dataclass(frozen=True)
class SlotNeed:
    """An Interest slot of the topic and how many cards it still needs this round."""

    slot: str
    venue: str
    need: int


@dataclass(frozen=True)
class Pick:
    """A card Select took, with everything the card and its statistics record."""

    paper_id: int
    slot: str
    venue: str
    position: int  # 1 for the topic's first card of the round
    score: float
    factors: scoring.Factors
    quality: float
    interest: float
    membership: float
    label: Label | None
    earlier: int  # cards the reader already had with this label before this one (n)
    eligible: int  # eligible Reserve papers of the slot's venue when it was taken


@dataclass
class TopicSelection:
    picks: list[Pick] = field(default_factory=list)
    empty: dict[str, dict[str, Any]] = field(default_factory=dict)
    reserve: int = 0  # unshown Reserve rows of the topic that are current Members
    eligible: int = 0
    excluded: dict[str, int] = field(default_factory=dict)


def _exclusion(row: Mapping[str, Any], quality: float | None, floor: int) -> str | None:
    if row["negative_hits"]:
        return "negative"
    if quality is None:
        return "no_quality"
    if quality < floor:
        return "below_floor"
    return None


def select_topic(
    ctx: RunContext, attributes: Attributes, topic_id: str, rows: Sequence[Mapping[str, Any]],
    members: Mapping[int, float], slots: Sequence[SlotNeed],
) -> TopicSelection:
    """Select one topic's cards for `slots` from its Reserve `rows` (`Database.reserve_rows`).

    `members` holds the topic's current Members and their membership probabilities; Reserve rows of papers that left
    the topic are skipped.
    """
    weights = ctx.settings.select
    floor = ctx.profile.tau_q
    result = TopicSelection()
    rows = [row for row in rows if row["paper_id"] in members]
    result.reserve = len(rows)
    ids = [row["paper_id"] for row in rows]
    quality = attributes.quality.values(ctx, topic_id, ids) if ids else {}
    interest = attributes.interest.values(ctx, topic_id, ids) if ids else {}
    labels = attributes.diversity.labels(ctx, topic_id, ids) if ids else {}
    shown = Counter(attributes.diversity.shown(ctx, topic_id)) if ids else Counter()
    bounds = scoring.interest_bounds(interest.values())
    # A paper the Interest module leaves out counts as the lowest value of the Reserve.
    lowest = bounds[0]

    eligible, excluded = [], Counter()
    for row in rows:
        reason = _exclusion(row, quality.get(row["paper_id"]), floor)
        if reason is None:
            eligible.append(row)
        else:
            excluded[reason] += 1
    result.eligible = len(eligible)
    result.excluded = dict(sorted(excluded.items()))

    need = {slot.venue: slot.need for slot in slots if slot.need > 0}
    slot_of = {slot.venue: slot.slot for slot in slots}
    left = {row["paper_id"]: row for row in eligible}

    def factors(paper_id: int) -> scoring.Factors:
        label = labels.get(paper_id)
        n = shown[label.id] if label is not None else 0
        return scoring.Factors(
            diversity=scoring.diversity_factor(n, weights.diversity_step),
            quality=scoring.quality_factor(quality[paper_id], *weights.quality_range),
            interest=scoring.interest_factor(interest.get(paper_id, lowest), bounds, *weights.interest_range),
        )

    while need:
        open_rows = [row for row in left.values() if need.get(row["venue"], 0) > 0]
        if not open_rows:
            break
        scored = [(scoring.combine(factors(row["paper_id"])), row) for row in open_rows]
        score, row = max(scored, key=lambda item: (item[0], quality[item[1]["paper_id"]], -item[1]["paper_id"]))
        paper_id, venue = row["paper_id"], row["venue"]
        label = labels.get(paper_id)
        earlier = shown[label.id] if label is not None else 0
        result.picks.append(Pick(
            paper_id=paper_id, slot=slot_of[venue], venue=venue, position=len(result.picks) + 1, score=score,
            factors=factors(paper_id), quality=quality[paper_id], interest=interest.get(paper_id, lowest),
            membership=members[paper_id], label=label, earlier=earlier,
            eligible=sum(item["venue"] == venue for item in left.values()),
        ))
        if label is not None:
            shown[label.id] += 1
        del left[paper_id]
        need[venue] -= 1
        if not need[venue]:
            del need[venue]

    eligible_venues = Counter(row["venue"] for row in eligible)
    for venue, missing in need.items():
        at_venue = [row for row in rows if row["venue"] == venue]
        entry: dict[str, Any] = {"missing": missing}
        if not at_venue:
            entry["reason"] = RESERVE_EMPTY
        elif not eligible_venues[venue]:
            entry["reason"] = ALL_EXCLUDED
            entry["excluded"] = dict(sorted(Counter(
                _exclusion(item, quality.get(item["paper_id"]), floor) for item in at_venue
            ).items()))
        else:
            entry["reason"] = RAN_OUT
        result.empty[slot_of[venue]] = entry
    return result


def selection_record(pick: Pick, topic_id: str, neighbors: list[dict[str, Any]]) -> dict[str, Any]:
    """What a card's Screening stores about how Select took it (`selection_json`)."""
    return {
        "method": "select",
        "venue": pick.venue,
        "pool": pick.eligible,
        "topics": [{"id": topic_id, "score": round(pick.membership, 4), "rank": None}],
        "score": round(pick.score, 4),
        "factors": {key: round(value, 4) for key, value in vars(pick.factors).items()},
        "quality": round(pick.quality, 3),
        "interest": round(pick.interest, 4),
        "diversity": None if pick.label is None else {
            "label_id": pick.label.id, "label": pick.label.statement, "earlier": pick.earlier,
        },
        "neighbors": neighbors,
    }
