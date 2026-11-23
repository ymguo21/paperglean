"""Apply the quality threshold and negative constraints."""

from paperglean.models import Candidate, Decision, Screening


def decide(candidate: Candidate, screening: Screening, tau_q: int) -> Decision:
    """Apply the same acceptance rule to interest and exploration candidates."""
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
    )
