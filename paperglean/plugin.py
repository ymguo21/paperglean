"""Stable API for venue, daily feed, full-text fetcher, search source and embedding provider plugins.

Put a Python file in `<PAPERGLEAN_HOME>/shared/plugins/` (by default `user/shared/plugins/`), or
install a distribution that names a plugin module in the `paperglean.plugins` entry-point group.
PaperGlean imports plugin files in name order, then entry-point modules sorted by distribution
and entry-point name, before reading settings and profiles, so the venue ids they register can be
used in the profile, `decision_overrides`, `sources.<id>` options and `paperglean ingest`. See
`docs/plugins.md` for the author's guide and `paperglean.testing` for offline tests.

Compatibility: `API_VERSION` is 2. Within one API version, changes to the names exported here,
the decorator and factory signatures, and the public fields of the classes exported here (`Record`,
`VenueSpec`, `IngestContext`, `FetchContext`, `Document`, `SearchContext`, ...) are additive only: new names, new optional keyword
arguments, new fields with defaults. Anything else raises `API_VERSION`.

    from paperglean.plugin import Record, conference, journal

    @journal("tmlr", name="TMLR", route="ml", hosts={"api2.openreview.net": 1.0})
    def fetch(ctx):
        response = ctx.client.get("https://...")      # paced per host
        for item in response.json():
            yield Record(title=..., abstract=..., authors=(...), paper_date=..., url=..., pdf_url=...)

    @conference("aistats", name="AISTATS", route="ml")
    class Aistats:
        def editions(self, ctx) -> list[int]:          # years with accepted papers, newest first
            ...
        def fetch(self, ctx):                          # ctx.year is the edition being ingested
            yield Record(..., decision_raw="Oral")

Every venue names its full-text `route`: `ml` (arXiv first; for ML papers) or `ai4bio` (PubMed Central
and the publisher first, preprints after; for journal articles with a DOI, PubMed records and bioRxiv).

`ctx` is an `IngestContext`: `year`, `since`, `limit`, `options` (validated `sources.<id>`),
`env`, `decision_overrides`, `today`, `client` and `count(name)` for extra ingest stats.
PaperGlean fills each `Record`'s source, bucket, venue name and (for conferences) year, drops
records published before `ctx.since`, stops at `ctx.limit`, and then applies
`decision_overrides`. A conference record without `decision_type` gets the decorator's
`default_decision` (untiered unless set).

To reuse a source family with other parameters, register one of its factories:

    from paperglean.plugin import openreview_venue, register
    register(openreview_venue("colm", "COLM", venue_id="colmweb.org/{year}/Conference"))   # route ml

A feed is a source of new papers that every daily run collects, like arXiv. Its papers follow the
recency window (`arxiv_window_days`), fill a topic's Interest count of their own (`interest.<id>`; feeds
have no Explore queue), and are collected only for a reader who lists the id in `feeds` in profile.yaml:

    from paperglean.plugin import Record, feed

    @feed("my_preprints", name="My Preprints", route="ml", hosts={"api.preprints.example": 1.0})
    def fetch(ctx):                                    # papers published from ctx.since to ctx.today
        for item in ctx.client.get("https://api.preprints.example/new", params={"from": ctx.since}).json():
            yield Record(title=..., abstract=..., authors=(...), paper_date=..., url=..., pdf_url=...)

A full-text fetcher tries one more place to find a paper's PDF or text. Register it by name and
add the name to a route in settings, `fulltext.ml` or `fulltext.ai4bio` (fetchers not listed there never run):

    from paperglean.plugin import ExtractionError, fetcher

    @fetcher("my_library", hosts={"library.example.org": 1.0}, description="My Library PDF", version="published")
    def my_library(ctx):                               # ctx: FetchContext
        if not ctx.record.doi:
            raise ExtractionError("no DOI")            # permanent miss for this paper
        return ctx.download(f"https://library.example.org/pdf/{ctx.record.doi}", "no PDF URL")

Return PDF bytes, a text-only `Document`, or None to step aside. Raise `ExtractionError` when the
source will never have the paper (at once, without a request, when the record lacks the identifier
the source needs) and `TransientPDFError` when a later day may succeed. Use `ctx.arxiv_id()` (a lazy
arXiv lookup), `ctx.client` (paced), `ctx.env` for provider keys, `ctx.route` (`ml` or `ai4bio`) and
`ctx.figures` (False when only the text is wanted). `version` says whether the source holds the
published version or a preprint.

A search source finds papers by keywords for `paperglean paper search <name>` and the MCP
`search` tool once the user lists its name in `search.sources`. Return the index's best hits, most
relevant first; PaperGlean drops papers before `since`, adds citation counts, sorts and trims them
as it does for the built-in sources:

    from paperglean.plugin import SearchContext, search_source

    @search_source("my_index", description="My Index (materials science)", hosts={"api.example.org": 1.0})
    def my_index(ctx: SearchContext):                  # keywords, since, env, max_results, client
        params = {"q": ctx.keywords, "rows": ctx.max_results}
        for item in ctx.client.get("https://api.example.org/search", params=params).raise_for_status().json():
            yield ctx.record(title=item["title"], url=item["url"], abstract=item["abstract"], doi=item["doi"])

`ctx.record(title=..., url=..., **fields)` builds a `SourceRecord` from this source; any other
`SourceRecord` field may be given. Raise `SourceError` for a failure the index reports; HTTP errors
are reported without their URL.

An embedding provider turns titles and abstracts into vectors. Register a factory by name and
select it with `embedding.provider` in settings (docs/embedding-providers.md):

    from paperglean.plugin import EmbeddingContext, HttpEmbeddingClient, embedding_provider

    class MyClient(HttpEmbeddingClient):
        def embed_batch(self, http, texts):            # raw vectors in input order
            response = self.post_json(http, "https://embed.example.org/v1/embed",
                                      headers={"Authorization": f"Bearer {self.api_key}"},
                                      payload={"model": self.model, "texts": list(texts)})
            return response["vectors"]

    @embedding_provider("my_service", options=validate, vector_options=("input_type",))
    def create(ctx: EmbeddingContext):               # model, dimensions, api_key, base_url, options, env
        return MyClient(model=ctx.model, dimensions=ctx.dimensions, api_key=ctx.api_key)

`embed(texts)` returns a float32 array of shape `(len(texts), ctx.dimensions)` with unit-length
rows (`normalize_vectors` checks and normalises raw values). `options` validates
`embedding.options.<name>`; `vector_options` names options that change the vectors, so changing
one re-embeds the pool; `needs_api_key=False` allows running without `EMBED_API_KEY`. Raise
`EmbeddingError` for failures and `EmbeddingRateLimitError` when the service keeps rate-limiting.

An LLM backend performs PaperGlean's structured calls over another protocol. Register a factory by
name and select it with `llm.backend` in settings (docs/llm-backends.md):

    from paperglean.plugin import LLMContext, LLMError, LLMRequest, LLMResult, Usage, llm_backend

    @llm_backend("my_llm", env=("MY_LLM_REGION",))
    def create(ctx: LLMContext):                     # model, api_key, base_url, options, env
        return MyClient(ctx)                         # complete(request) -> LLMResult; optional close()

`complete` returns the parsed JSON object and its `Usage`, raises `LLMError(transient=True)` for
outages (`LLMError.from_http` classifies httpx errors) and `LLMOutputError` for an unusable reply.

A contribution profile adds a field's contribution types and scoring guidance to a rubric without
copying its prompt; users enable it with `screening.profiles` (docs/rubrics.md):

    from paperglean.plugin import ContributionProfile, ContributionType, register_profile

    register_profile(ContributionProfile(
        id="statistics", rubric="ml", choice="...", calibration="Calibrate so score 4 = ...",
        types=(ContributionType("Methodology", "new estimator or test.", ("`originality` high: ...",)),),
    ))

`register_rubric(Rubric(...))` adds a whole rubric (template, output schema, own profiles).

A plugin that needs its own credential declares it with `env=`, on `@fetcher`, `@search_source`,
`@journal`, `@conference`, `@feed`, `@embedding_provider`, `@llm_backend` or `VenueSpec`:

    @fetcher("core_pdf", hosts={"api.example.org": 1.0}, env=("CORE_API_KEY",))
    def core_pdf(ctx):
        key = ctx.env.get("CORE_API_KEY")              # None when unset; never print it

PaperGlean then loads each declared variable from the process environment or
`user/shared/.env` into `ctx.env`, and `paperglean check` warns about declared variables that are
unset. Names use uppercase letters, digits and `_`.
"""

import inspect
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

from paperglean.embed.base import (
    EmbeddingClient, EmbeddingError, EmbeddingRateLimitError, HttpEmbeddingClient, normalize_vectors,
)
from paperglean.embed.registry import EmbeddingContext, embedding_provider
from paperglean.llm.base import LLMError, LLMOutputError, LLMRequest, LLMResult, Usage
from paperglean.llm.registry import LLMContext, llm_backend
from paperglean.models import Bucket, DecisionType, SourceRecord
from paperglean.papers.download import ExtractionError, TransientPDFError
from paperglean.papers import plugins as _plugins
from paperglean.papers.fetchers import Document, FetchContext, fetcher
from paperglean.papers.search_sources import SearchContext, SourceError, search_source
from paperglean.screen import rubrics as _rubrics
from paperglean.screen.rubrics import ContributionProfile, ContributionType, Rubric
from paperglean.sources import registry
from paperglean.sources.families import crossref_journal, openreview_venue, pmlr_venue, pubmed_journal
from paperglean.sources.registry import IngestContext, VenueSpec

__all__ = [
    "API_VERSION", "Bucket", "ContributionProfile", "ContributionType", "DecisionType", "Document", "EmbeddingClient",
    "EmbeddingContext", "EmbeddingError", "EmbeddingRateLimitError", "ExtractionError", "FetchContext",
    "HttpEmbeddingClient", "IngestContext", "LLMContext", "LLMError", "LLMOutputError", "LLMRequest", "LLMResult",
    "Record", "Rubric", "SearchContext", "SourceError", "SourceRecord", "TransientPDFError", "Usage", "VenueSpec",
    "conference", "crossref_journal", "embedding_provider", "feed", "fetcher", "journal", "llm_backend",
    "normalize_vectors", "openreview_venue", "pmlr_venue", "pubmed_journal", "register", "register_profile", "register_rubric",
    "search_source",
]

API_VERSION = 2


@dataclass(frozen=True, kw_only=True)
class Record:
    """One paper yielded by a plugin's `fetch`; PaperGlean completes it into a `SourceRecord`."""

    title: str
    abstract: str
    url: str
    paper_date: date
    authors: Sequence[str] = ()
    pdf_url: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    openreview_id: str | None = None
    source_id: str | None = None  # default: url
    decision_raw: str | None = None
    decision_type: DecisionType | str | None = None
    rating_mean: float | None = None
    article_type: str | None = None
    venue_year: int | None = None  # default: ctx.year for conferences
    raw: dict[str, Any] = field(default_factory=dict)
    pmid: str | None = None
    pmcid: str | None = None  # "PMC" and digits
    preprint_doi: str | None = None  # the DOI of the preprint this record publishes (bioRxiv, medRxiv, ...)

    def to_source_record(
        self, spec: VenueSpec, ctx: IngestContext, *, default_decision: DecisionType | None = None,
    ) -> SourceRecord:
        problems = [name for name in ("title", "url") if not isinstance(getattr(self, name), str)
                    or not getattr(self, name).strip()]
        if not isinstance(self.paper_date, date):
            problems.append("paper_date")
        if problems:
            raise ValueError(f"{spec.id} yielded a Record without a valid {', '.join(problems)}")
        conference = spec.bucket == Bucket.CONFERENCE
        decision = self.decision_type or (default_decision if conference else None)
        return SourceRecord(
            source=spec.id,
            source_id=self.source_id or self.url,
            bucket=spec.bucket,
            title=self.title,
            abstract=self.abstract or "",
            authors=tuple(self.authors),
            paper_date=self.paper_date,
            url=self.url,
            pdf_url=self.pdf_url,
            doi=self.doi,
            arxiv_id=self.arxiv_id,
            openreview_id=self.openreview_id,
            pmid=self.pmid,
            pmcid=self.pmcid,
            preprint_doi=self.preprint_doi,
            venue=spec.name,
            venue_year=(self.venue_year or ctx.year) if conference else None,
            decision_raw=self.decision_raw,
            decision_type=DecisionType(decision) if decision else None,
            rating_mean=self.rating_mean,
            article_type=self.article_type,
            raw=dict(self.raw),
        )


def _origin(target: object = None, depth: int = 2) -> str:
    if (origin := _plugins.current_origin()) is not None:
        return origin
    module = sys.modules.get(getattr(target, "__module__", "") or "")
    path = getattr(module, "__file__", None)
    if path is None:
        frame = sys._getframe(depth)
        path = frame.f_globals.get("__file__")
    return str(path) if path else "plugin"


def _records(
    fetch: Callable[[IngestContext], Any], default_decision: DecisionType | None,
) -> Callable[[IngestContext], Iterator[SourceRecord]]:
    def run(ctx: IngestContext) -> Iterator[SourceRecord]:
        spec = ctx.venue
        count = 0
        if ctx.limit == 0:
            return
        for item in fetch(ctx) or ():
            if isinstance(item, Record):
                item = item.to_source_record(spec, ctx, default_decision=default_decision)
            elif isinstance(item, SourceRecord):
                if item.venue != spec.name or item.bucket != spec.bucket:
                    item = replace(item, venue=spec.name, bucket=spec.bucket)
            else:
                raise TypeError(f"{spec.id} yielded {type(item).__name__}; yield Record(...) instead")
            if ctx.since is not None and item.paper_date is not None and item.paper_date < ctx.since:
                continue
            yield item
            count += 1
            if ctx.limit is not None and count >= ctx.limit:
                return

    return run


def _options(target: object, options: Callable | None) -> Callable | None:
    if options is not None:
        return options
    method = getattr(target, "options", None)
    return method if callable(method) else None


def register(spec: VenueSpec) -> VenueSpec:
    """Register a venue, recording the calling plugin file as its origin."""
    if spec.origin == "builtin":
        spec = replace(spec, origin=_origin())
    return registry.register(spec)


def register_profile(profile: ContributionProfile) -> ContributionProfile:
    """Add a contribution profile to the rubric it names, recording the calling plugin file as its origin."""
    if profile.origin == "builtin":
        profile = replace(profile, origin=_origin())
    return _rubrics.register_profile(profile)


def register_rubric(rubric: Rubric) -> Rubric:
    """Register a whole rubric (template, output schema and own profiles), recording the calling plugin file."""
    if rubric.origin == "builtin":
        rubric = replace(rubric, origin=_origin())
    return _rubrics.register_rubric(rubric)


def _decorator(
    bucket: Bucket, id: str, *, name: str, route: str, hosts: Mapping[str, float] | None,
    options: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None,
    editions: Callable[[IngestContext], list[int]] | None, default_decision: DecisionType | None,
    env: Iterable[str],
):
    def decorate(target):
        instance = target() if inspect.isclass(target) else None
        fetch = getattr(instance, "fetch", None) if instance is not None else target
        if not callable(fetch):
            raise TypeError(f"Venue {id} needs a fetch(ctx) function or a class with a fetch method")
        found_editions = editions or (getattr(instance, "editions", None) if instance is not None else None)
        registry.register(VenueSpec(
            id=id, name=name, bucket=bucket, fetch=_records(fetch, default_decision),
            editions=found_editions if bucket == Bucket.CONFERENCE else None,
            hosts=dict(hosts or {}), options=_options(instance, options), origin=_origin(target, 3),
            env=_plugins.env_names(env, f"Venue {id}"), route=route,
        ))
        return target

    return decorate


def journal(
    id: str, *, name: str, route: str, hosts: Mapping[str, float] | None = None,
    options: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    env: Iterable[str] = (),
):
    """Register a journal from a `fetch(ctx)` function or a class with a `fetch` method.

    `route` is the full-text route of the journal's papers: `ml` (arXiv first; ML papers) or `ai4bio`
    (PubMed Central and the publisher first, preprints after; journal articles with a DOI, PubMed records,
    bioRxiv). `hosts` maps each host the source requests to the minimum seconds between requests.
    `options` (or an `options(self, raw)` method) validates `sources.<id>` from settings and
    returns the mapping passed as `ctx.options`; raise ValueError to reject it. `env` names the
    environment variables the venue reads from `ctx.env`.
    """
    return _decorator(Bucket.JOURNAL, id, name=name, route=route, hosts=hosts, options=options, editions=None,
                      default_decision=None, env=env)


def feed(
    id: str, *, name: str, route: str, hosts: Mapping[str, float] | None = None,
    options: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    env: Iterable[str] = (),
):
    """Register a daily feed from a `fetch(ctx)` function or a class with a `fetch` method.

    Every daily run whose reader lists the id in `feeds` in profile.yaml calls `fetch` with `ctx.since`
    (the day after the feed's last completed collection, within the recency window) and
    `ctx.today`; yield the papers published in between. A failing feed is reported and the run
    goes on. `paperglean ingest <id> --dry-run` tries it. The arguments are as for `journal`.
    """
    return _decorator(Bucket.FEED, id, name=name, route=route, hosts=hosts, options=options, editions=None,
                      default_decision=None, env=env)


def conference(
    id: str, *, name: str, route: str, hosts: Mapping[str, float] | None = None,
    options: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    editions: Callable[[IngestContext], list[int]] | None = None,
    default_decision: DecisionType | str = DecisionType.UNTIERED,
    env: Iterable[str] = (),
):
    """Register a conference from a class with `editions(ctx)` and `fetch(ctx)` methods.

    A plain `fetch(ctx)` function also works when `editions=` is given. `editions` returns the
    years with accepted papers; PaperGlean ingests the newest by default and accepts `--year`
    within the latest five editions. The other arguments are as for `journal`.
    """
    return _decorator(Bucket.CONFERENCE, id, name=name, route=route, hosts=hosts, options=options,
                      editions=editions, default_decision=DecisionType(default_decision), env=env)
