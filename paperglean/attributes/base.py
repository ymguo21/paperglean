"""Attribute interfaces shared by both paths. See docs/development/attributes.md."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

from paperglean.pipeline.coverage import centred

if TYPE_CHECKING:
    from paperglean.config import Settings
    from paperglean.membership import MembershipModels
    from paperglean.profile import Profile
    from paperglean.store.db import Database


@dataclass(frozen=True)
class RunContext:
    """What a daily run hands an attribute: the database, settings, profile and run date."""

    db: "Database"
    settings: "Settings"
    profile: "Profile"
    run_date: date
    members: dict[str, dict[int, float]] = field(default_factory=dict)
    models: "MembershipModels | None" = None

    @cached_property
    def vectors(self) -> dict[int, np.ndarray]:
        return self.db.embedding_vectors(self.settings.embedding.space, self.settings.embedding.dimensions)

    @cached_property
    def pool_rows(self) -> dict[int, np.ndarray]:
        if not self.vectors:
            return {}
        vectors = np.stack(list(self.vectors.values()))
        return dict(zip(self.vectors, centred(vectors, vectors), strict=True))

    @cached_property
    def clusters(self) -> dict[int, int]:
        return self.db.paper_clusters()

    @cached_property
    def cluster_kinds(self) -> dict[int, str]:
        from paperglean.discovery import cluster_states

        return {cluster_id: state.kind for cluster_id, state in cluster_states(
            self.db, self.profile, self.models,
        ).items()}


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


# Interest rests on its prior while a paper has less than one Card's worth of evidence.
PRIOR_EVIDENCE = 1.0


@dataclass(frozen=True)
class InterestScore:
    value: float
    prior: float
    evidence_weight: float

    @property
    def on_prior(self) -> bool:
        return self.evidence_weight < PRIOR_EVIDENCE


class Interest(Attribute):
    """Interest is the probability from 0 to 1 that the reader engages with a paper."""

    name = "interest"

    def values(self, ctx: RunContext, topic_id: str | None, paper_ids: Sequence[int]) -> dict[int, float]:
        """Each paper's probability, with `topic_id=None` for Explore."""
        raise NotImplementedError

    def scores(self, ctx: RunContext, topic_id: str | None, paper_ids: Sequence[int]) -> dict[int, InterestScore]:
        values = self.values(ctx, topic_id, paper_ids)
        return {paper_id: InterestScore(value, 0.5, 0.0) for paper_id, value in values.items()}

    def ranked_topics(self, ctx: RunContext) -> frozenset[str]:
        """The active Topics whose Slots rank by Interest, each validated on the Cards its own Slots picked; the other
        Topics use untiered picks."""
        return frozenset()

    def explore_auc(self, ctx: RunContext) -> float | None:
        """How well Interest ranks Explore Cards within a held-out fold."""
        return None


@dataclass(frozen=True)
class Attributes:
    """The modules a run uses."""

    quality: Quality
    interest: Interest

    def __iter__(self):
        return iter((self.quality, self.interest))
