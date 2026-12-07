"""What an attribute module provides to Select: the interface Diversity, Quality and Interest implement.

docs/development/attributes.md explains the interface for module authors. In short, each attribute is one object
with three methods:

- `update(ctx)`: the attribute's work in a daily run (label new papers, refit a model, ...), once per run after the
  read stage and before Select. Returns its run statistics as a JSON-ready dict.
- the raw value Select needs for papers of a topic: `labels` and `shown` for Diversity, `values` for Quality and
  Interest.
- `estimate(ctx, topic_id, paper_ids)`: the raw value before a paper is read, for the reading order. Optional: the
  neutral default knows nothing and returns `{}`.

A module never maps its raw value onto a weight: Select does that (`paperglean/pipeline/scoring.py`, settings
`select`), so the combination can change without touching any attribute.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from paperglean.config import Settings
    from paperglean.profile import Profile
    from paperglean.store.db import Database


@dataclass(frozen=True)
class RunContext:
    """What a daily run hands an attribute.

    `reserve` maps each active topic id to the paper ids in its Reserve (screened Members not shown yet), as the
    read stage left it; `cards` maps each active topic id to the paper ids of the cards the topic has published,
    oldest first. Both are empty outside a daily run (for example in `paperglean status`).
    """

    db: "Database"
    settings: "Settings"
    profile: "Profile"
    run_date: date
    reserve: Mapping[str, Sequence[int]] = field(default_factory=dict)
    cards: Mapping[str, Sequence[int]] = field(default_factory=dict)


@dataclass(frozen=True)
class Label:
    """A Diversity label: its id (unique within the database) and its one-sentence statement."""

    id: int
    statement: str


class Attribute:
    """What every attribute shares. `name` is the key its run statistics are stored under (`attributes.<name>`)."""

    name = ""

    def update(self, ctx: RunContext) -> dict[str, Any]:
        """Do this attribute's work for a daily run; return its statistics (JSON-ready).

        Put any LLM usage under the key `llm` as {calls, tokens_in, tokens_cached, tokens_out}: the run adds it to its
        totals. Raise only for a fault that must stop the run; a provider outage should be recorded and survived.
        """
        return {}

    def estimate(self, ctx: RunContext, topic_id: str, paper_ids: Sequence[int]) -> dict[int, float]:
        """The raw value expected for papers not read yet, for the reading order; papers left out are unknown."""
        return {}


class Diversity(Attribute):
    """The raw value is n, the number of cards the reader has had in this topic with the paper's label.

    Select computes n itself as `shown(...)[label.id]` plus the cards it selects with that label in the run, so the
    module provides the label of each paper and the count per label. An unlabelled paper has n = 0. `estimate`
    returns an expected n.
    """

    name = "diversity"

    def labels(self, ctx: RunContext, topic_id: str, paper_ids: Sequence[int]) -> dict[int, Label]:
        """Each paper's label in the topic; unlabelled papers are left out."""
        raise NotImplementedError

    def shown(self, ctx: RunContext, topic_id: str) -> dict[int, int]:
        """Label id: the number of cards the topic has published with that label."""
        raise NotImplementedError


class Quality(Attribute):
    """The raw value is a number from 1 to 5 for every screened paper."""

    name = "quality"

    def values(self, ctx: RunContext, topic_id: str, paper_ids: Sequence[int]) -> dict[int, float]:
        """Each screened paper's Quality, 1 to 5; papers without a Screening are left out (and never selected)."""
        raise NotImplementedError


class Interest(Attribute):
    """The raw value is a probability from 0 to 1 that the reader engages with the paper, for any paper with a
    vector. Do not rescale it: Select maps it onto its own range."""

    name = "interest"

    def values(self, ctx: RunContext, topic_id: str, paper_ids: Sequence[int]) -> dict[int, float]:
        """Each paper's probability; a paper left out counts as the lowest value among the topic's Reserve."""
        raise NotImplementedError


@dataclass(frozen=True)
class Attributes:
    """The three modules a run uses."""

    diversity: Diversity
    quality: Quality
    interest: Interest

    def __iter__(self):
        return iter((self.diversity, self.quality, self.interest))
