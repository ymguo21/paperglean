from datetime import date

import pytest

from paperglean.decide import decide
from paperglean.models import Candidate, Path, Screening


@pytest.mark.parametrize(("path", "queue", "queue_topic"), [
    (Path.INTEREST, "interest.arxiv", "t_icl"),
    (Path.EXPLORE, "explore.jmlr", None),
])
@pytest.mark.parametrize(
    "quality,negative,floor,reason",
    [
        (3.0, False, 3, None),
        (2.5, False, 3, "low_quality"),
        (3.5, False, 3.5, None),
        (4.0, False, 4.5, "low_quality"),
        (1.0, True, 3, "negative"),
        (5.0, True, 3, "negative"),
    ],
)
def test_both_paths_apply_the_same_rules(path, queue, queue_topic, quality, negative, floor, reason):
    candidate = Candidate(
        paper_id=1, run_date=date(2026, 11, 21), path=path, queue=queue, queue_topic=queue_topic,
        queue_pos=1, gate_score=0.0, topic_scores={}, gate_model_version="test",
    )
    screening = Screening(
        paper_id=1, llm_model="test", profile_hash="test", score_capped=True,
        output={
            "negative_hits": ["A constraint"] if negative else [],
            "topic": {"topic_id": None, "suggested_topic": "Sample topic"},
        },
    )
    decision = decide(candidate, screening, floor, quality)
    assert decision.passed is (reason is None)
    assert decision.reject_reason == reason
    assert decision.quality == quality and decision.tau_q == floor
    assert decision.score_capped is True
    assert decision.suggested_topic == "Sample topic"
