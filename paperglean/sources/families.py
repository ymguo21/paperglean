"""Source families: venue factories shared by built-ins and plugins.

Each factory returns a `VenueSpec` ready for `registry.register`. Adapters are imported when a
venue is fetched, so loading the registry stays cheap.
"""

import re
from collections.abc import Iterator, Sequence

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
    origin: str = "builtin",
) -> VenueSpec:
    """A conference whose accepted papers carry the OpenReview venue id `venue_id`.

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

    return VenueSpec(id=id, name=name, bucket=Bucket.CONFERENCE, fetch=fetch, editions=editions, origin=origin)


def pmlr_venue(
    id: str, name: str, match: str, *, decision: DecisionType = DecisionType.UNTIERED, origin: str = "builtin",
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

    return VenueSpec(id=id, name=name, bucket=Bucket.CONFERENCE, fetch=fetch, editions=editions, origin=origin)


def crossref_journal(
    id: str, name: str, issn: str, *, types: Sequence[str] = CROSSREF_TYPES, origin: str = "builtin",
) -> VenueSpec:
    """A journal listed by ISSN in Crossref. Articles without an abstract are skipped and counted."""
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

    return VenueSpec(id=id, name=name, bucket=Bucket.JOURNAL, fetch=fetch, origin=origin)
