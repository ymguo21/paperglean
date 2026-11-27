"""Resolve bibliographic references to source records."""

from dataclasses import replace
from functools import partial

from . import arxiv, openreview, pubmed, s2
from .errors import SourceError, source_errors
from .host import card_lookup
from .models import SourceRecord
from .refs import Ref, parse_ref


def _first(*lookups, seed: bool = False) -> SourceRecord | None:
    failures = []
    for lookup in lookups:
        try:
            if record := lookup():
                return record
        except SourceError as exc:
            failures.append(exc)
    if failures and not seed:
        raise failures[-1]
    return None


def resolve(
    ref: Ref | str, *, s2_api_key: str | None = None,
    ncbi_api_key: str | None = None, user: str | None = None, seed: bool = False,
) -> SourceRecord | None:
    """Resolve a paper. Seed callers retain title fallback and accept only profile ref kinds."""
    if isinstance(ref, str):
        try:
            ref = parse_ref(ref)
        except ValueError:
            if seed:
                return None
            raise
    kind, value = ref.kind, ref.value
    if seed and kind not in {"title", "arxiv"}:
        return None
    if kind == "card":
        lookup = card_lookup()
        if lookup is None:
            raise ValueError("Card references are not available here; use an identifier, URL or title instead")
        target, ids, venue_pdf = lookup(ref, user)
        record = resolve(target, s2_api_key=s2_api_key, ncbi_api_key=ncbi_api_key)
        if record:
            return replace(
                record, arxiv_id=record.arxiv_id or ids.get("arxiv"), doi=record.doi or ids.get("doi"),
                openreview_id=record.openreview_id or ids.get("openreview"),
                raw={**record.raw, "venue_pdf": venue_pdf},
            )
        return None

    adapter = arxiv.ArxivAdapter()
    if kind == "arxiv":
        with source_errors("arXiv"):
            return adapter.lookup_id(value)
    if kind == "title":
        def arxiv_title():
            with source_errors("arXiv"):
                return adapter.lookup_title(value)

        return _first(
            arxiv_title,
            partial(openreview.lookup_title, value),
            partial(pubmed.lookup_title, value, ncbi_api_key),
            partial(s2.lookup_title, value, s2_api_key),
            seed=seed,
        )
    if kind == "doi":
        return _first(
            partial(s2.lookup, s2.graph_id(ref), s2_api_key),
            partial(pubmed.lookup_doi, value, ncbi_api_key),
        )
    if kind == "openreview":
        return openreview.lookup(value)
    if kind == "pmid":
        return pubmed.lookup(value, ncbi_api_key)
    return s2.lookup(value, s2_api_key)
