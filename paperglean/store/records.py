"""Small result records returned by the query methods."""

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Feedback:
    """A card's stored feedback; every field is None (read False) when the card has none."""

    interest: int | None = None
    quality: int | None = None
    note: str | None = None
    read: bool = False
    read_at: str | None = None
    deep_marked_at: str | None = None
    deep_done_at: str | None = None


@dataclass(frozen=True, kw_only=True)
class ResearchMap:
    """When and in which embedding space the research map was last rebuilt."""

    version: str
    built_on: str
    embedding_model: str
    dim: int
    papers: int


@dataclass(frozen=True, kw_only=True)
class Cluster:
    """One research-map cluster, without its centroid."""

    id: int
    area: int
    size: int
    label: str | None
    keywords: list[str]


@dataclass(frozen=True, kw_only=True)
class PaperLinks:
    """The identifiers and PDF link a paper's listing gave."""

    arxiv_id: str | None
    doi: str | None
    openreview_id: str | None
    title: str
    pdf_url: str | None


@dataclass(frozen=True, kw_only=True)
class DiversityLabel:
    """One Diversity label of a topic: its statement, inclusion criterion and fixed example (the claim of the first
    paper that received it). `merged_into` is the label it was merged into, None while it is active."""

    id: int
    topic_id: str
    statement: str
    criterion: str
    example: str
    example_paper_id: int
    created_on: str
    merged_into: int | None = None
    merged_on: str | None = None
