"""The venues PaperGlean ships with, registered through the same API as plugins."""

import re
from collections.abc import Iterator, Mapping
from typing import Any

from paperglean.models import Bucket, SourceRecord
from paperglean.sources import registry
from paperglean.sources.families import openreview_venue, pmlr_venue
from paperglean.sources.registry import IngestContext, VenueSpec

NATMI_ISSN = "2522-5839"
NATMI_DEFAULTS = {"article_types": ["Article"]}
ARXIV_CATEGORY = re.compile(r"[a-z][a-z-]*(?:\.[A-Z]{2})?")


def _arxiv(ctx: IngestContext) -> Iterator[SourceRecord]:
    from paperglean.papers.arxiv import ArxivAdapter

    return ArxivAdapter(ctx.options["categories"], until=ctx.today).fetch(since=ctx.since, limit=ctx.limit)


def _arxiv_options(raw: Mapping[str, Any]) -> dict[str, Any]:
    """arXiv's only option, `categories`, comes from `arxiv_categories` in profile.yaml."""
    from paperglean.papers.arxiv import DEFAULT_CATEGORIES

    unknown = sorted(map(str, raw.keys() - {"categories"}))
    if unknown:
        raise ValueError(f"unknown options {', '.join(unknown)} (allowed: categories)")
    categories = raw.get("categories", list(DEFAULT_CATEGORIES))
    if (
        not isinstance(categories, list | tuple) or not categories or len(set(categories)) != len(categories)
        or not all(isinstance(code, str) and ARXIV_CATEGORY.fullmatch(code) for code in categories)
    ):
        raise ValueError("categories must contain distinct arXiv category codes")
    return {"categories": tuple(categories)}


def _jmlr(ctx: IngestContext) -> Iterator[SourceRecord]:
    from paperglean.sources.jmlr import JmlrAdapter

    return JmlrAdapter().fetch(since=ctx.since, limit=ctx.limit)


def _natmi(ctx: IngestContext) -> Iterator[SourceRecord]:
    from paperglean.sources.natmi import NatmiAdapter

    return NatmiAdapter(ctx.options["article_types"], issn=NATMI_ISSN).fetch(
        since=ctx.since, limit=ctx.limit,
    )


def _natmi_options(raw: Mapping[str, Any]) -> dict[str, Any]:
    unknown = sorted(map(str, raw.keys() - NATMI_DEFAULTS.keys()))
    if unknown:
        raise ValueError(f"unknown options {', '.join(unknown)} (allowed: article_types)")
    options = {**NATMI_DEFAULTS, **raw}
    types = options["article_types"]
    if not isinstance(types, list) or not all(isinstance(kind, str) and kind.strip() for kind in types):
        raise ValueError("article_types must be a list of strings")
    return options


def register_builtins() -> None:
    for spec in (
        VenueSpec(id="arxiv", name="arXiv", bucket=Bucket.FEED, fetch=_arxiv, options=_arxiv_options),
        openreview_venue("iclr", "ICLR"),
        openreview_venue("icml", "ICML"),
        openreview_venue("neurips", "NeurIPS"),
        pmlr_venue("colt", "COLT", "COLT|Conference on Learning Theory"),
        VenueSpec(id="jmlr", name="JMLR", bucket=Bucket.JOURNAL, fetch=_jmlr),
        VenueSpec(
            id="natmi", name="Nature Machine Intelligence", bucket=Bucket.JOURNAL, fetch=_natmi,
            options=_natmi_options,
        ),
    ):
        if registry.get(spec.id) is None:
            registry.register(spec)
