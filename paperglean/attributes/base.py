"""What an attribute module provides to the Interest path: the interface Quality and Interest implement.

docs/development/attributes.md explains the interface for module authors. In short, each attribute is one object
with two methods:

- `update(ctx)`: the attribute's work in a daily run (refit a calibration, retrain a model, ...), once per run before
  the Interest path screens anything. Returns its run statistics as a JSON-ready dict.
- `values(ctx, topic_id, paper_ids)`: the raw value for papers of a topic.

A module never decides what is shown: the Interest loop (`paperglean/daily.py`, settings `select`) does, so the
selection can change without touching any attribute.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from paperglean.config import Settings
    from paperglean.profile import Profile
    from paperglean.store.db import Database


@dataclass(frozen=True)
class RunContext:
    """What a daily run hands an attribute: the database, settings, profile and run date."""

    db: "Database"
    settings: "Settings"
    profile: "Profile"
    run_date: date


class Attribute:
    """What every attribute shares. `name` is the key its run statistics are stored under (`attributes.<name>`)."""

    name = ""

    def update(self, ctx: RunContext) -> dict[str, Any]:
        """Do this attribute's work for a daily run; return its statistics (JSON-ready).

        Put any LLM usage under the key `llm` as {calls, tokens_in, tokens_cached, tokens_out}: the run adds it to its
        totals. Raise only for a fault that must stop the run; a provider outage should be recorded and survived.
        """
        return {}


class Quality(Attribute):
    """The raw value is a number from 1 to 5 for every screened paper."""

    name = "quality"

    def values(self, ctx: RunContext, topic_id: str, paper_ids: Sequence[int]) -> dict[int, float]:
        """Each screened paper's Quality, 1 to 5; papers without a Screening are left out."""
        raise NotImplementedError


class Interest(Attribute):
    """The raw value is a probability from 0 to 1 that the reader engages with the paper, for any paper with a
    vector. The Interest loop ranks a slot's unread Members by it to cut them into tiers."""

    name = "interest"

    def values(self, ctx: RunContext, topic_id: str, paper_ids: Sequence[int]) -> dict[int, float]:
        """Each paper's probability; a paper left out counts as the lowest value among the slot's Members."""
        raise NotImplementedError

    def within_topic_auc(self, ctx: RunContext) -> float | None:
        """How well the values rank papers within one topic (a cross-validated AUC), or None when they rank
        nothing (a neutral model). Tiers are used only when this reaches `select.min_interest_auc`."""
        return None


@dataclass(frozen=True)
class Attributes:
    """The modules a run uses."""

    quality: Quality
    interest: Interest

    def __iter__(self):
        return iter((self.quality, self.interest))
