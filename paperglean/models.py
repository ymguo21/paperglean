"""Records exchanged by PaperGlean pipeline stages."""

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from typing import Any


class Status(StrEnum):
    INGESTED = "ingested"
    EMBEDDED = "embedded"
    AGED_OUT = "aged_out"
    EXTRACT_FAILED = "extract_failed"
    SCREEN_FAILED = "screen_failed"
    REJECTED = "rejected"
    CARDED = "carded"


class Bucket(StrEnum):
    ARXIV = "arxiv"
    JOURNAL = "journal"
    CONFERENCE = "conference"


class DecisionType(StrEnum):
    ORAL = "oral"
    SPOTLIGHT = "spotlight"
    POSTER = "poster"
    UNTIERED = "untiered"


class Path(StrEnum):
    INTEREST = "interest"
    EXPLORE = "explore"


class Queue(StrEnum):
    INTEREST_ARXIV = "interest.arxiv"
    INTEREST_JOURNAL = "interest.journal"
    INTEREST_CONFERENCE = "interest.conference"
    EXPLORE_JOURNAL = "explore.journal"
    EXPLORE_CONFERENCE = "explore.conference"


class ExtractionMethod(StrEnum):
    HTML = "html"
    HTML_BY_TITLE = "html_by_title"
    PDF = "pdf"


@dataclass(frozen=True, kw_only=True)
class PaperMetadata:
    title: str
    abstract: str
    authors: tuple[str, ...]
    paper_date: date
    bucket: Bucket
    url: str
    pdf_url: str | None = None
    arxiv_id: str | None = None
    doi: str | None = None
    openreview_id: str | None = None
    venue: str | None = None
    venue_year: int | None = None
    decision_raw: str | None = None
    decision_type: DecisionType | None = None
    rating_mean: float | None = None


@dataclass(frozen=True, kw_only=True)
class SourceRecord(PaperMetadata):
    source: str
    source_id: str
    paper_date: date | None
    s2_id: str | None = None
    pmid: str | None = None
    citation_count: int | None = None
    article_type: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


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
    queue: Queue
    queue_pos: int
    gate_score: float | None
    topic_scores: dict[str, float]
    gate_model_version: str | None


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
    quality: int
    score_capped: bool
    topic_id: str | None
    suggested_topic: str | None
    passed: bool
    reject_reason: str | None
    tau_q: int
