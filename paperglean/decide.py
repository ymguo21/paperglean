"""Apply the quality threshold, negative constraints and what the reader already knows."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from paperglean.models import Candidate, Decision, Path, Screening
from paperglean.pipeline.theses import VARIANT, withhold
from paperglean.store.records import Thesis


@dataclass(frozen=True)
class ThesisRule:
    """What an Interest screening labelled against its topic's theses is decided with: the theses it was compared
    with, the count of published variants of one thesis in the window, and their limit."""

    sent: Sequence[Thesis]
    variants: Callable[[int], int]
    limit: int


def decide(candidate: Candidate, screening: Screening, tau_q: int, theses: ThesisRule | None = None) -> Decision:
    """Apply the same acceptance rule to interest and exploration candidates.

    With `theses`, an Interest paper that passes and that screening placed under the topic whose queue picked it is
    then withheld (reject reason `repeat`) when it repeats what its thesis's cards showed, is a variant of a thesis
    that already had its share in the window, or is on a thesis the reader has seen enough of
    (`pipeline.theses.withhold`).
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

    label = output.get("thesis") if theses is not None else None
    relation = label["relation"] if label else None
    known_id = label["thesis_id"] if label else None
    withheld = None
    if (
        label and reject_reason is None and candidate.path == Path.INTEREST
        and output["topic"]["topic_id"] == candidate.queue_topic
    ):
        matched = next((item for item in theses.sent if item.id == known_id), None)
        variants = theses.variants(known_id) if relation == VARIANT and matched is not None else 0
        withheld = withhold(relation, matched, variants, theses.limit)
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
        thesis_relation=relation,
        thesis_id=known_id,
        thesis_withheld=withheld,
    )
