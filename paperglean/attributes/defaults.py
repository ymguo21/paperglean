"""The neutral built-in attributes: what the Interest path uses until a real module is wired in.

- Quality: the score stored with the paper's Screening (`screenings.quality`, 1 to 5).
- Interest: the same probability for every paper, so Interest changes nothing.
"""

from collections.abc import Sequence

from paperglean.attributes.base import Interest, Quality, RunContext

# The probability the constant Interest gives every paper.
NEUTRAL_INTEREST = 0.5


class ScreeningScore(Quality):
    def values(self, ctx: RunContext, topic_id: str, paper_ids: Sequence[int]) -> dict[int, float]:
        return {paper: float(score) for paper, score in ctx.db.screening_qualities(paper_ids).items()}


class ConstantInterest(Interest):
    def values(self, ctx: RunContext, topic_id: str, paper_ids: Sequence[int]) -> dict[int, float]:
        return dict.fromkeys(paper_ids, NEUTRAL_INTEREST)
