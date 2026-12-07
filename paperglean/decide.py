"""Apply the quality threshold, negative constraints and what the reader already knows."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from paperglean.models import Candidate, Decision, Path, Screening
from paperglean.pipeline.insights import NEW_SETTING, withhold
from paperglean.store.records import Insight


@dataclass(frozen=True)
class InsightRule:
    """What an Interest screening labelled against its topic's known insights is decided with: the insights it was
    compared with, the count of published new-setting cards of one insight in the window, and their limit."""

    sent: Sequence[Insight]
    variants: Callable[[int], int]
    limit: int


def decide(candidate: Candidate, screening: Screening, tau_q: int, insights: InsightRule | None = None) -> Decision:
    """Apply the same acceptance rule to interest and exploration candidates.

    With `insights`, an Interest paper that passes and that screening placed under the topic whose queue picked it
    is then withheld (reject reason `repeat`) when it repeats a known insight, extends one the reader has seen
    enough of, or extends one that already had its share of new settings (`pipeline.insights.withhold`).
    """
    output = screening.output
    quality = output["quality"]["score"]
    score_capped = screening.score_capped
    if output["quality"]["soundness"]["rating"] == "major_concerns" and quality > 2:
        quality = 2
        score_capped = True

    reject_reason = None
    if output["negative_hits"]:
        reject_reason = "negative"
    elif quality < tau_q:
        reject_reason = "low_quality"

    label = output.get("insight") if insights is not None else None
    relation = label["relation"] if label else None
    known_id = label["known_id"] if label else None
    withheld = None
    if (
        label and reject_reason is None and candidate.path == Path.INTEREST
        and output["topic"]["topic_id"] == candidate.queue_topic
    ):
        matched = next((item for item in insights.sent if item.id == known_id), None)
        variants = insights.variants(known_id) if relation == NEW_SETTING and matched is not None else 0
        withheld = withhold(relation, matched, variants, insights.limit)
        if withheld is not None:
            reject_reason = "repeat"

    return Decision(
        paper_id=candidate.paper_id,
        path=candidate.path,
        quality=quality,
        score_capped=score_capped,
        topic_id=output["topic"]["topic_id"],
        suggested_topic=output["topic"]["suggested_topic"],
        passed=reject_reason is None,
        reject_reason=reject_reason,
        tau_q=tau_q,
        insight_relation=relation,
        insight_id=known_id,
        insight_withheld=withheld,
    )
