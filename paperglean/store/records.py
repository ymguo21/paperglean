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
class Upserted:
    """What `upsert_paper_match` did with one record.

    `paper_id` is the stored paper the record was attached to (or inserted as); `status` that paper's
    status before the record arrived (None when it was inserted); `conflicts` the other stored papers a
    matching rule pointed at, which were left as they were.
    """

    paper_id: int
    status: str | None
    conflicts: tuple[int, ...] = ()

    @property
    def added(self) -> bool:
        return self.status is None
