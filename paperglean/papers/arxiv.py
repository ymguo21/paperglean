"""arXiv Atom API collection and lookup."""

import re
from collections.abc import Iterator, Sequence
from datetime import date, datetime, timezone
from xml.etree import ElementTree

import httpx

from paperglean.models import Bucket, SourceRecord
from paperglean.papers.errors import SourceError, source_errors
from paperglean.papers.rate import retry_api_get, source_client
from paperglean.papers.refs import arxiv_id, is_arxiv_id, unversioned
from paperglean.store.db import normalize_title

API_URL = "https://export.arxiv.org/api/query"
DEFAULT_CATEGORIES = ("cs.LG", "cs.AI", "stat.ML")
_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}
_KEYWORD = re.compile(r"[^\w-]+")


def _entries(
    client: httpx.Client, params: dict, *, previous_total: int = 0,
) -> tuple[list[ElementTree.Element], int]:
    def get() -> tuple[list[ElementTree.Element], int]:
        response = client.get(API_URL, params=params)
        response.raise_for_status()
        feed = ElementTree.fromstring(response.content)
        if feed.tag != f"{{{_NS['atom']}}}feed":
            raise ValueError("Expected an arXiv Atom feed")
        entries = feed.findall("atom:entry", _NS)
        total = previous_total
        if "start" in params:
            reported = feed.findtext("opensearch:totalResults", namespaces=_NS)
            total = max(previous_total, int(reported or 0))
            expected = min(params["max_results"], total - params["start"])
            if len(entries) < expected:
                raise SourceError("arXiv", f"incomplete results page at offset {params['start']}", 503)
        return entries, total

    return retry_api_get(get)


def _record(entry: ElementTree.Element) -> SourceRecord:
    def text(field: str) -> str:
        return " ".join(entry.findtext(field, default="", namespaces=_NS).split())

    raw_id = text("atom:id")
    identifier = arxiv_id(raw_id)
    published = text("atom:published")
    title = text("atom:title")
    if not identifier or not published or not title:
        raise ValueError(f"Invalid arXiv entry: {title or raw_id}")
    source_id = unversioned(identifier)
    primary = entry.find("arxiv:primary_category", _NS)
    return SourceRecord(
        source="arxiv",
        source_id=source_id,
        bucket=Bucket.ARXIV,
        arxiv_id=source_id,
        title=title,
        abstract=text("atom:summary"),
        authors=tuple(
            " ".join(author.text.split())
            for author in entry.findall("atom:author/atom:name", _NS)
            if author.text
        ),
        paper_date=date.fromisoformat(published[:10]),
        url=f"https://arxiv.org/abs/{source_id}",
        pdf_url=f"https://arxiv.org/pdf/{source_id}",
        doi=text("arxiv:doi") or None,
        raw={
            "id": raw_id,
            "published": published,
            "updated": text("atom:updated"),
            "primary_category": primary.get("term") if primary is not None else None,
            "categories": [category.get("term") for category in entry.findall("atom:category", _NS)],
        },
    )


class ArxivAdapter:
    def __init__(
        self,
        categories: Sequence[str] = DEFAULT_CATEGORIES,
        *,
        include_cross_list: bool = True,
        until: date | None = None,
    ):
        self.categories = tuple(categories)
        self.include_cross_list = include_cross_list
        self.until = until

    def _client(self) -> httpx.Client:
        return source_client(timeout=30)

    def _page(self, client: httpx.Client, params: dict) -> list[SourceRecord]:
        entries, _ = _entries(client, params)
        return [_record(entry) for entry in entries]

    def fetch(
        self, *, since: date | None = None, limit: int | None = None
    ) -> Iterator[SourceRecord]:
        until = self.until or datetime.now(timezone.utc).date()
        if not self.categories or limit == 0 or (since is not None and since > until):
            return
        query = "(" + " OR ".join(f"cat:{category}" for category in self.categories) + ")"
        if since is not None or self.until is not None:
            start = since or date(1991, 1, 1)
            query += f" AND submittedDate:[{start:%Y%m%d}0000 TO {until:%Y%m%d}2359]"
        offset = 0
        total = 0
        seen = set()
        with source_errors("arXiv"), self._client() as client:
            while limit is None or len(seen) < limit:
                page_size = 100 if limit is None else min(100, limit - len(seen))
                entries, total = _entries(client, {
                    "search_query": query,
                    "start": offset,
                    "max_results": page_size,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                }, previous_total=total)
                for entry in entries:
                    record = _record(entry)
                    if record.source_id in seen or (since and record.paper_date < since):
                        continue
                    if record.paper_date > until:
                        continue
                    if not self.include_cross_list and record.raw["primary_category"] not in self.categories:
                        continue
                    seen.add(record.source_id)
                    yield record
                offset += len(entries)
                if len(entries) < page_size or (total and offset >= total):
                    break

    def lookup_id(self, arxiv_id: str) -> SourceRecord | None:
        if not is_arxiv_id(arxiv_id):
            return None
        with self._client() as client:
            records = self._page(client, {"id_list": arxiv_id, "max_results": 1})
        canonical = unversioned(arxiv_id)
        return next((record for record in records if record.arxiv_id == canonical), None)

    def lookup_title(self, title: str) -> SourceRecord | None:
        with self._client() as client:
            entry = _title_entry(client, title, normalize_title(title), require_abstract=True)
        return _record(entry) if entry is not None else None


def _title_entry(
    client: httpx.Client, title: str, title_key: str, *, require_abstract: bool = False,
) -> ElementTree.Element | None:
    if not title_key:
        return None
    phrase = " ".join(title.replace('"', " ").split())
    entries, _ = _entries(client, {"search_query": f'ti:"{phrase}"', "max_results": 50})
    for entry in entries:
        if normalize_title(entry.findtext("atom:title", "", _NS)) == title_key:
            if not arxiv_id(entry.findtext("atom:id", namespaces=_NS)):
                continue
            if require_abstract and not entry.findtext("atom:summary", "", _NS).strip():
                continue
            return entry
    return None


def lookup_title_id(client: httpx.Client, title: str, title_key: str) -> str | None:
    entry = _title_entry(client, title, title_key)
    return arxiv_id(entry.findtext("atom:id", namespaces=_NS)) if entry is not None else None


def search(keywords: str, since: int | None) -> list[SourceRecord]:
    words = [_KEYWORD.sub("", word).strip("-") for word in keywords.split()]
    query = " AND ".join(f"all:{word}" for word in words if word)
    if not query:
        raise ValueError("arXiv search requires at least one keyword")
    if since is not None:
        today = datetime.now(timezone.utc).date()
        if since > today.year:
            return []
        query += f" AND submittedDate:[{since:04}01010000 TO {today:%Y%m%d}2359]"
    adapter = ArxivAdapter()
    with source_errors("arXiv"), adapter._client() as client:
        return adapter._page(client, {"search_query": query, "max_results": 100, "sortBy": "relevance"})
