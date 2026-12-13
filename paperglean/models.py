"""Records exchanged by PaperGlean pipeline stages."""

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from typing import Any

from paperglean.papers.models import Bucket, DecisionType, PaperMetadata, SourceRecord  # noqa: F401  (re-exported)


class Status(StrEnum):
    INGESTED = "ingested"
    EMBEDDED = "embedded"
    AGED_OUT = "aged_out"
    EXTRACT_FAILED = "extract_failed"
    SCREEN_FAILED = "screen_failed"
    REJECTED = "rejected"
    CARDED = "carded"


class Path(StrEnum):
    INTEREST = "interest"
    EXPLORE = "explore"


# Retired queue name for an earlier `interest.published` profile block; kept reserved so old profiles get a clear
# error and earlier screening rows (`interest.published`) still resolve to each paper's own venue.
PUBLISHED = "published"


class ExtractionMethod(StrEnum):
    HTML = "html"
    HTML_BY_TITLE = "html_by_title"
    PDF = "pdf"
    XML = "xml"  # JATS XML (PMC, bioRxiv)


@dataclass(frozen=True, kw_only=True)
class Paper(PaperMetadata):
    id: int
    norm_title: str
    first_seen_at: str
    status: Status
    status_detail: str | None = None
    updated_at: str


@dataclass(frozen=True, kw_only=True)
class PoolScore:
    paper_id: int
    gate_score: float
    topic_scores: dict[str, float]
    gate_model_version: str


@dataclass(frozen=True, kw_only=True)
class Candidate:
    paper_id: int
    run_date: date
    path: Path
    queue: str
    queue_topic: str | None
    queue_pos: int
    gate_score: float | None
    topic_scores: dict[str, float]
    gate_model_version: str | None
    # Why the paper was chosen: method, topic ranks or Explore cluster, and nearest evidence.
    selection: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class Extraction:
    paper_id: int
    method: ExtractionMethod | None
    outline: tuple[str, ...] = ()
    intro: str | None = None
    conclusion: str | None = None
    error: str | None = None

    @property
    def has_conclusion(self) -> bool:
        return bool(self.conclusion)


@dataclass(frozen=True, kw_only=True)
class Screening:
    paper_id: int
    llm_model: str
    profile_hash: str
    output: dict[str, Any]
    tokens_in: int = 0
    tokens_cached: int = 0
    tokens_out: int = 0
    score_capped: bool = False
    calls: int = 1
    first_usage: tuple[int, int, int] | None = None


@dataclass(frozen=True, kw_only=True)
class Decision:
    paper_id: int
    path: Path
    quality: float  # the Quality the floor was applied to
    score_capped: bool
    topic_id: str | None
    suggested_topic: str | None
    passed: bool
    reject_reason: str | None
    tau_q: float
