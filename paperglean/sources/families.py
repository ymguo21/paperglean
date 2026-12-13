"""Source families: venue factories shared by built-ins and plugins.

Each factory returns a `VenueSpec` ready for `registry.register`. Adapters are imported when a
venue is fetched, so loading the registry stays cheap.
"""

import re
from collections.abc import Iterator, Sequence
from urllib.parse import urlsplit

from paperglean.models import Bucket, DecisionType, SourceRecord
from paperglean.sources.registry import IngestContext, VenueSpec

OPENREVIEW_VENUE_ID = "{name}.cc/{year}/Conference"
CROSSREF_TYPES = ("journal-article",)
_ISSN = re.compile(r"[0-9]{4}-[0-9]{3}[0-9X]")


def _check_template(template: str, name: str) -> str:
    if not isinstance(template, str) or "{year}" not in template:
        raise ValueError("venue_id must be a string containing {year}")
    try:
        template.format(name=name, year=2026)
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(f"venue_id may only use {{name}} and {{year}} ({exc})") from None
    return template


def openreview_venue(
    id: str, name: str, *, venue_id: str = OPENREVIEW_VENUE_ID, rating_field: str | None = None,
    route: str = "ml", origin: str = "builtin",
) -> VenueSpec:
    """A conference whose accepted papers carry the OpenReview venue id `venue_id`, on the `ml` route by default.

    `venue_id` is a template with `{name}` and `{year}`, for example
    `"colmweb.org/{year}/Conference"`. `rating_field` names the review field holding scores
    when the usual ones (rating, recommendation, ...) are absent.
    """
    _check_template(venue_id, name)

    def adapter(year: int):
        from paperglean.sources import openreview

        return openreview.OpenReviewAdapter(name, year, venue_id=venue_id, rating_field=rating_field)

    def fetch(ctx: IngestContext) -> Iterator[SourceRecord]:
        return adapter(ctx.year).fetch(since=ctx.since, limit=ctx.limit)

    def editions(ctx: IngestContext) -> list[int]:
        """The newest year with accepted papers, probing back over the supported editions."""
        today = ctx.today
        for year in range(today.year + 1, today.year - ctx.editions, -1):
            if next(adapter(year).fetch(limit=1), None) is not None:
                return [year]
        raise ValueError(f"OpenReview lists no accepted {name} papers since {today.year - ctx.editions + 1}")

    return VenueSpec(
        id=id, name=name, bucket=Bucket.CONFERENCE, fetch=fetch, editions=editions, origin=origin, route=route,
    )


def pmlr_venue(
    id: str, name: str, match: str, *, decision: DecisionType = DecisionType.UNTIERED, route: str = "ml",
    origin: str = "builtin",
) -> VenueSpec:
    """A conference published in PMLR; `match` is a regex for its volume titles before the year."""
    if not isinstance(match, str) or not match.strip():
        raise ValueError("match must be a nonempty regular expression")
    try:
        re.compile(match)
    except re.error as exc:
        raise ValueError(f"match is not a valid regular expression ({exc})") from None
    decision = DecisionType(decision)

    def fetch(ctx: IngestContext) -> Iterator[SourceRecord]:
        from paperglean.sources import pmlr

        return pmlr.PmlrAdapter(name, match, ctx.year, source=id, decision=decision).fetch(
            since=ctx.since, limit=ctx.limit,
        )

    def editions(ctx: IngestContext) -> list[int]:
        from paperglean.sources import pmlr

        return pmlr.editions(name, match)

    return VenueSpec(
        id=id, name=name, bucket=Bucket.CONFERENCE, fetch=fetch, editions=editions, origin=origin, route=route,
    )


def crossref_journal(
    id: str, name: str, issn: str, *, route: str, types: Sequence[str] = CROSSREF_TYPES, origin: str = "builtin",
) -> VenueSpec:
    """A journal listed by ISSN in Crossref. Articles without an abstract are skipped and counted.

    `route` is the full-text route of its papers: `ml` or `ai4bio`, as Crossref serves journals of every field.
    """
    if not isinstance(issn, str) or not _ISSN.fullmatch(issn.upper()):
        raise ValueError("issn must look like 1234-567X")
    if isinstance(types, str) or not types or not all(isinstance(kind, str) and kind.strip() for kind in types):
        raise ValueError("types must be a nonempty list of Crossref work types")
    types = tuple(types)

    def fetch(ctx: IngestContext) -> Iterator[SourceRecord]:
        from paperglean.sources import crossref

        return crossref.CrossrefAdapter(
            name, issn.upper(), source=id, types=types, client=ctx.client, skipped=ctx.stats,
        ).fetch(since=ctx.since, limit=ctx.limit)

    return VenueSpec(id=id, name=name, bucket=Bucket.JOURNAL, fetch=fetch, origin=origin, route=route)


def _pdf_template(pdf_url: str | None) -> str | None:
    if pdf_url is None:
        return None
    if not isinstance(pdf_url, str) or urlsplit(pdf_url).scheme != "https" or not urlsplit(pdf_url).hostname:
        raise ValueError("pdf_url must be an https URL template")
    try:
        pdf_url.format(doi="10.1/x", doi_suffix="x")
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(f"pdf_url may only use {{doi}} and {{doi_suffix}} ({exc})") from None
    return pdf_url


def pubmed_journal(
    id: str, name: str, abbreviation: str, *, pdf_url: str | None = None, query: str | None = None,
    route: str = "ai4bio", origin: str = "builtin",
) -> VenueSpec:
    """A journal listed in PubMed under its title abbreviation (`"Nat Methods"`), research articles only.

    Records come from NCBI E-utilities, newest first, dated by the day PubMed entered them. Articles
    whose publication types include a review, news, comment, editorial, erratum, letter or retraction
    are skipped (option `dropped_types` under `sources.<id>`), and so are articles without an abstract.
    `pdf_url` is a template for the publisher's PDF, with `{doi}` or `{doi_suffix}` (the DOI after its
    first slash), for journals whose articles are openly available there. `query` is a PubMed search
    expression ANDed to the journal and date query, so only matching records are listed; readers replace
    it with `query` under `sources.<id>` (an empty string lists every record). `NCBI_API_KEY` is optional.
    """
    if not isinstance(abbreviation, str) or not abbreviation.strip() or '"' in abbreviation:
        raise ValueError("abbreviation must be the journal's PubMed title abbreviation, such as Nat Methods")
    abbreviation = " ".join(abbreviation.split())
    template = _pdf_template(pdf_url)
    if query is not None and (not isinstance(query, str) or not query.strip()):
        raise ValueError("query must be a nonempty PubMed search expression")

    def fetch(ctx: IngestContext) -> Iterator[SourceRecord]:
        from paperglean.papers.pubmed import KEY
        from paperglean.sources.pubmed import PubmedAdapter

        return PubmedAdapter(
            name, abbreviation, source=id, until=ctx.today, client=ctx.client,
            dropped_types=ctx.options["dropped_types"], key=ctx.env.get(KEY), pdf_url=template, query=ctx.options["query"],
            stats=ctx.stats,
        ).fetch(since=ctx.since, limit=ctx.limit)

    def options(raw):
        from paperglean.sources.pubmed import validate_options

        return validate_options(raw, query=query)

    hosts = {urlsplit(template).hostname: 1.0} if template else {}
    return VenueSpec(
        id=id, name=name, bucket=Bucket.JOURNAL, fetch=fetch, options=options, hosts=hosts, origin=origin,
        env=("NCBI_API_KEY",), route=route,
    )
