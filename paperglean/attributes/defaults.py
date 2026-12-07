"""The neutral built-in attributes: what Select uses until a real module is wired in.

- Diversity: no labels, so every paper has n = 0 and Diversity changes nothing.
- Quality: the score stored with the paper's Screening (`screenings.quality`, 1 to 5).
- Interest: the same probability for every paper, so Interest changes nothing.
"""

from collections.abc import Sequence

from paperglean.attributes.base import Diversity, Interest, Label, Quality, RunContext

# The probability the constant Interest gives every paper.
NEUTRAL_INTEREST = 0.5


class NoLabels(Diversity):
    def labels(self, ctx: RunContext, topic_id: str, paper_ids: Sequence[int]) -> dict[int, Label]:
        return {}

    def shown(self, ctx: RunContext, topic_id: str) -> dict[int, int]:
        return {}


class ScreeningScore(Quality):
    def values(self, ctx: RunContext, topic_id: str, paper_ids: Sequence[int]) -> dict[int, float]:
        return {paper: float(score) for paper, score in ctx.db.screening_qualities(paper_ids).items()}


class ConstantInterest(Interest):
    def values(self, ctx: RunContext, topic_id: str, paper_ids: Sequence[int]) -> dict[int, float]:
        return dict.fromkeys(paper_ids, NEUTRAL_INTEREST)

    def estimate(self, ctx: RunContext, topic_id: str, paper_ids: Sequence[int]) -> dict[int, float]:
        # Interest needs only the paper's vector, so it is known before reading.
        return self.values(ctx, topic_id, paper_ids)
