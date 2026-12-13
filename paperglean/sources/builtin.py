"""The venues PaperGlean ships with, registered through the same API as plugins."""

import re
from collections.abc import Iterator, Mapping
from typing import Any

from paperglean.models import Bucket, SourceRecord
from paperglean.sources import registry
from paperglean.sources.families import openreview_venue, pmlr_venue, pubmed_journal
from paperglean.sources.registry import IngestContext, VenueSpec

NATMI_ISSN = "2522-5839"
NATMI_DEFAULTS = {"article_types": ["Article"]}
NATURE_PDF = "https://www.nature.com/articles/{doi_suffix}.pdf"  # open-access articles only; others get a page
# Nature Communications publishes all natural sciences; by default only records whose title or abstract
# mentions an ML or a molecular-biology term are listed (`sources.natcomm.query` replaces it).
NATCOMM_QUERY = (
    '"machine learning"[tiab] OR "deep learning"[tiab] OR "neural network"[tiab] OR "neural networks"[tiab] OR '
    '"language model"[tiab] OR "language models"[tiab] OR "foundation model"[tiab] OR "foundation models"[tiab] OR '
    '"artificial intelligence"[tiab] OR "single-cell"[tiab] OR "single cell"[tiab] OR genom*[tiab] OR '
    'transcriptom*[tiab] OR protein[tiab] OR proteins[tiab] OR RNA[tiab] OR DNA[tiab] OR gene[tiab] OR genes[tiab]'
)
# Biology journals listed through PubMed: (id, name, PubMed title abbreviation, publisher PDF template, query).
PUBMED_JOURNALS = (
    ("natmeth", "Nature Methods", "Nat Methods", NATURE_PDF, None),
    ("natbiotech", "Nature Biotechnology", "Nat Biotechnol", NATURE_PDF, None),
    ("natgenet", "Nature Genetics", "Nat Genet", NATURE_PDF, None),
    ("genomebiol", "Genome Biology", "Genome Biol", "https://genomebiology.biomedcentral.com/counter/pdf/{doi}", None),
    ("cellsyst", "Cell Systems", "Cell Syst", None, None),
    ("natcomm", "Nature Communications", "Nat Commun", NATURE_PDF, NATCOMM_QUERY),
)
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


def _biorxiv(ctx: IngestContext) -> Iterator[SourceRecord]:
    from paperglean.sources import biorxiv

    return biorxiv.fetch(ctx.client, ctx.options["categories"], ctx.since, ctx.today, ctx.stats)


def _biorxiv_options(raw: Mapping[str, Any]) -> dict[str, Any]:
    from paperglean.sources.biorxiv import validate_options

    return validate_options(raw)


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
        VenueSpec(id="arxiv", name="arXiv", bucket=Bucket.FEED, fetch=_arxiv, options=_arxiv_options, route="ml"),
        VenueSpec(
            id="biorxiv", name="bioRxiv", bucket=Bucket.FEED, fetch=_biorxiv, options=_biorxiv_options,
            hosts={"api.biorxiv.org": 1.0}, route="ai4bio",
        ),
        openreview_venue("iclr", "ICLR"),
        openreview_venue("icml", "ICML"),
        openreview_venue("neurips", "NeurIPS"),
        pmlr_venue("colt", "COLT", "COLT|Conference on Learning Theory"),
        VenueSpec(id="jmlr", name="JMLR", bucket=Bucket.JOURNAL, fetch=_jmlr, route="ml"),
        VenueSpec(
            id="natmi", name="Nature Machine Intelligence", bucket=Bucket.JOURNAL, fetch=_natmi,
            options=_natmi_options, route="ai4bio",
        ),
        *(
            pubmed_journal(id, name, abbreviation, pdf_url=pdf_url, query=query)
            for id, name, abbreviation, pdf_url, query in PUBMED_JOURNALS
        ),
    ):
        if registry.get(spec.id) is None:
            registry.register(spec)
