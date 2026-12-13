"""Paper operations shared by command-line front ends and the MCP server."""

import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from . import openreview, pubmed, resolve, s2, search_sources
from .config import PaperSettings
from .errors import SourceError
from .listing import listed, record_dict
from .models import SourceRecord
from .refs import Ref

SORTS = ("relevance", "date", "citations")


@dataclass
class Listing:
    results: list[SourceRecord]
    notices: list[str]


@dataclass
class Shown:
    record: SourceRecord
    data: dict
    notices: list[str] = field(default_factory=list)
    metadata_failures: dict[str, str] = field(default_factory=dict)


class PaperService:
    """Resolve, search and fetch papers with the settings the host provides."""

    def __init__(self, settings: Callable[[list[Ref]], PaperSettings], user: str | None = None):
        """`settings` returns the settings for an operation on these refs; `user` selects cards, if the host has any."""
        self.settings = settings
        self.user = user

    def _context(self, refs: list[Ref]) -> tuple[PaperSettings, str | None, str | None]:
        settings = self.settings(refs)
        self._pubmed_key = settings.env.get(pubmed.KEY)
        return settings, settings.env.get("S2_API_KEY"), settings.env.get("OPENALEX_API_KEY")

    def _resolve(self, ref: Ref, s2_key: str | None, openalex_key: str | None) -> SourceRecord:
        try:
            record = resolve.resolve(
                ref, s2_api_key=s2_key, openalex_api_key=openalex_key, user=self.user,
                pubmed_key=getattr(self, "_pubmed_key", None),
            )
        except sqlite3.Error:
            raise ValueError(f"Could not read paper card {ref.value}") from None
        if record is None:
            raise ValueError(f"No paper found for {ref.kind}:{ref.value}")
        return record

    def _semantic_id(self, ref: Ref, s2_key: str | None, openalex_key: str | None) -> str:
        if identifier := s2.graph_id(ref):
            return identifier
        record = self._resolve(ref, s2_key, openalex_key)
        if identifier := s2.record_id(record):
            return identifier
        if match := s2.lookup_title(record.title, s2_key, for_seed=False):
            return match.s2_id
        raise ValueError(f"No Semantic Scholar ID found for {record.title}")

    def show(self, ref: Ref, *, for_fetch: bool = False) -> tuple[Shown, PaperSettings]:
        """Resolve a ref and enrich it with citation counts and any OpenReview rating."""
        settings, s2_key, openalex_key = self._context([ref])
        shown = Shown(record=self._resolve(ref, s2_key, openalex_key), data={})
        try:
            shown.record = s2.enrich([shown.record], s2_key)[0]
        except SourceError as exc:
            if not for_fetch:
                shown.notices.append(f"Citation counts unavailable ({exc})")
        if shown.record.openreview_id:
            try:
                shown.record = openreview.add_rating(shown.record)
            except SourceError as exc:
                if for_fetch:
                    shown.metadata_failures["openreview_rating"] = str(exc)
                else:
                    shown.notices.append(f"OpenReview rating unavailable ({exc})")
        shown.data = record_dict(shown.record)
        return shown, settings

    def fetch(
        self, ref: Ref, out: Path | None, *, route: str, via: Sequence[str] | None = None,
    ) -> tuple[Path, dict]:
        """Save the full text and figure pages, returning the directory and the record data.

        `route` (`ml` or `ai4bio`) picks the fetchers from settings; `via` runs only those fetchers, in that
        order, instead.
        """
        from .config import check_route
        from .fetchers import validate_order
        from .fulltext import fetch

        route = check_route(route)
        try:
            order = validate_order(list(via)) if via else None
        except ValueError as exc:
            raise ValueError(f"via: {exc}") from None
        shown, settings = self.show(ref, for_fetch=True)
        directory = fetch(
            shown.record, shown.data, settings, out, route=route, metadata_failures=shown.metadata_failures,
            order=order,
        )
        return directory, shown.data

    def search(
        self, source: str, keywords: str, *, since: int | None, sort: str, limit: int,
    ) -> Listing:
        """Search one source the settings enable (see `search_sources`), then filter, enrich, sort and trim its hits."""
        settings, s2_key, _ = self._context([])
        search_sources.enabled_source(source, settings.search_sources)
        if not keywords.strip():
            raise ValueError("Pass at least one keyword")
        records = search_sources.run_source(
            search_sources.SearchContext(source, keywords, since=since, env=settings.env),
        )
        return self._listed(records, since=since, sort=sort, limit=limit, s2_key=s2_key)

    def related(self, ref: Ref, action: str, *, since: int | None, sort: str, limit: int) -> Listing:
        """List papers citing (`citations`) or cited by (`references`) a paper."""
        settings, s2_key, openalex_key = self._context([ref])
        records = s2.related(self._semantic_id(ref, s2_key, openalex_key), action, s2_key)
        return self._listed(records, since=since, sort=sort, limit=limit, s2_key=s2_key)

    def similar(
        self, positives: list[Ref], negatives: list[Ref], *, since: int | None, sort: str, limit: int,
    ) -> Listing:
        settings, s2_key, openalex_key = self._context(positives + negatives)
        records = s2.similar(
            list(dict.fromkeys(self._semantic_id(ref, s2_key, openalex_key) for ref in positives)),
            list(dict.fromkeys(self._semantic_id(ref, s2_key, openalex_key) for ref in negatives)),
            s2_key,
        )
        return self._listed(records, since=since, sort=sort, limit=limit, s2_key=s2_key)

    @staticmethod
    def _listed(records, *, since, sort, limit, s2_key) -> Listing:
        results, notices = listed(records, since=since, sort=sort, limit=limit, api_key=s2_key)
        return Listing(results, notices)
