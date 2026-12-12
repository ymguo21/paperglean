"""Paper records exchanged by the paper tools."""

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from typing import Any


class Bucket(StrEnum):
    ARXIV = "arxiv"
    JOURNAL = "journal"
    CONFERENCE = "conference"
    # Every daily feed shares one bucket. arXiv was the only feed when papers were first stored, so the
    # stored value stays "arxiv" for every feed; FEED is the same member, for code that means any feed.
    FEED = "arxiv"


class DecisionType(StrEnum):
    ORAL = "oral"
    SPOTLIGHT = "spotlight"
    POSTER = "poster"
    UNTIERED = "untiered"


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
    pmid: str | None = None
    pmcid: str | None = None  # "PMC" and digits
    preprint_doi: str | None = None  # the DOI of a preprint version (bioRxiv, medRxiv, ...)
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
    openalex_id: str | None = None
    citation_count: int | None = None
    article_type: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)
