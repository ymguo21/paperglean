"""Apply the quality floor and negative constraints."""

from paperglean.models import Candidate, Decision, Screening


def reject_reason(output: dict, tau_q: float, quality: float) -> str | None:
    """Why a Screening fails: a negative-constraint hit, then a calibrated Quality under the floor `tau_q`."""
    if output["negative_hits"]:
        return "negative"
    if quality < tau_q:
        return "low_quality"
    return None


def decide(candidate: Candidate, screening: Screening, tau_q: float, quality: float) -> Decision:
    """Apply the same acceptance rule to interest and exploration candidates.

    `quality` is the paper's Quality, 1 to 5 (`paperglean.quality`), which the floor `tau_q` applies to.
    """
    output = screening.output
    reason = reject_reason(output, tau_q, quality)
    return Decision(
        paper_id=candidate.paper_id,
        path=candidate.path,
        quality=quality,
        score_capped=screening.score_capped,
        topic_id=output["topic"]["topic_id"],
        suggested_topic=output["topic"]["suggested_topic"],
        passed=reason is None,
        reject_reason=reason,
        tau_q=tau_q,
    )
