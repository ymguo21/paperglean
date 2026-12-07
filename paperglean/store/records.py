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
    seen_enough: str | None = None  # "thesis" or "facet": the reader has seen enough of the card's thesis or facet
    seen_enough_at: str | None = None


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
class TopicFacet:
    """One active facet of a topic; `centroid` is encoded (its length tells the dimensions it was built with).

    `source` is `discovered` (clustered from the topic's member papers) or `declared` (listed under the topic in
    the profile, with its id there in `declared_id` and its name in `label`). `members` counts its member papers at
    the last build.
    """

    id: int
    topic_id: str
    source: str
    centroid: bytes
    members: int
    keywords: list[str]
    label: str | None
    created_on: str
    declared_id: str | None = None


@dataclass(frozen=True, kw_only=True)
class FacetBuild:
    """When and in which embedding space a topic's facets were last rebuilt, and its member papers then."""

    topic_id: str
    built_on: str
    embedding_model: str
    dim: int
    members: int
    declared: str | None = None  # a signature of the declared facets the build used; None for builds without


@dataclass(frozen=True, kw_only=True)
class Thesis:
    """A claim that summarises a line of work in a topic, in English, with the cards published as instances of it.

    `source` is `screening` (a screening proposed it), `grouping` (the call that grouped existing cards into
    theses) or `upkeep` (written when theses were merged, split or rewritten). `cards` counts its cards;
    `recent` holds the "what it added" lines of its most recent cards, newest first; `seen_enough` is set when
    the reader marked one of its cards "seen enough of this thesis". `facet_id` is the facet most of its cards
    fall in.
    """

    id: int
    topic_id: str
    statement: str
    source: str
    facet_id: int | None
    created_on: str
    last_seen: str
    cards: int = 0
    seen_enough: bool = False
    recent: tuple[str, ...] = ()
