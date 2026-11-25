from datetime import date

import pytest

from paperglean.decide import decide
from paperglean.models import Candidate, Path, Screening


@pytest.mark.parametrize(("path", "queue", "queue_topic"), [
    (Path.INTEREST, "interest.arxiv", "t_icl"),
    (Path.EXPLORE, "explore.jmlr", None),
])
@pytest.mark.parametrize(
    "score,soundness,negative,threshold,expected_quality,reason,capped",
    [
        (3, "no_concerns", False, 3, 3, None, False),
        (3, "minor_concerns", False, 4, 3, "low_quality", False),
        (5, "major_concerns", False, 3, 2, "low_quality", True),
        (5, "major_concerns", False, 2, 2, None, True),
        (1, "no_concerns", True, 3, 1, "negative", False),
        (5, "no_concerns", True, 3, 5, "negative", False),
    ],
)
def test_both_paths_apply_the_same_rules(
    path, queue, queue_topic, score, soundness, negative, threshold, expected_quality, reason, capped,
):
    candidate = Candidate(
        paper_id=1, run_date=date(2026, 11, 21), path=path, queue=queue, queue_topic=queue_topic,
        queue_pos=1, gate_score=0.0, topic_scores={}, gate_model_version="test",
    )
    screening = Screening(
        paper_id=1, llm_model="test", profile_hash="test",
        output={
            "negative_hits": ["A constraint"] if negative else [],
            "quality": {"score": score, "soundness": {"rating": soundness}},
            "topic": {"topic_id": None, "suggested_topic": "Sample topic"},
        },
    )
    decision = decide(candidate, screening, threshold)
    assert decision.passed is (reason is None)
    assert decision.reject_reason == reason
    assert decision.quality == expected_quality
    assert decision.score_capped is capped
    assert decision.suggested_topic == "Sample topic"
    assert screening.output["quality"]["score"] == score
