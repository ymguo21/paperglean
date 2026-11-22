"""arXiv Atom API collection and lookup."""

import re
from collections.abc import Iterator, Sequence
from datetime import date, datetime, timezone
from xml.etree import ElementTree

import httpx

from paperflow.models import Bucket, SourceRecord
from paperflow.sources.arxiv_rate import arxiv_request_hooks
from paperflow.store.db import normalize_title

API_URL = "https://export.arxiv.org/api/query"
DEFAULT_CATEGORIES = ("cs.LG", "cs.AI", "stat.ML")
_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}
_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z][\w.-]*/\d{7})(?:v\d+)?", re.I)
_VERSION = re.compile(r"v\d+$")


def _record(entry: ElementTree.Element) -> SourceRecord:
    def text(field: str) -> str:
        return " ".join(entry.findtext(field, default="", namespaces=_NS).split())

    raw_id = text("atom:id")
    source_id = _VERSION.sub("", raw_id.partition("/abs/")[2])
    published = text("atom:published")
    title = text("atom:title")
    if not _ID.fullmatch(source_id) or not published or not title:
        raise ValueError(f"Invalid arXiv entry: {title or raw_id}")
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
        request_interval_seconds: float = 3,
        until: date | None = None,
    ):
        self.categories = tuple(categories)
        self.include_cross_list = include_cross_list
        self.request_interval = request_interval_seconds
        self.until = until

    def _client(self) -> httpx.Client:
        return httpx.Client(
            headers={"User-Agent": "paperflow/0.1"}, timeout=30,
            event_hooks=arxiv_request_hooks(self.request_interval),
        )

    def _page(self, client: httpx.Client, params: dict) -> list[SourceRecord]:
        response = client.get(API_URL, params=params)
        response.raise_for_status()
        feed = ElementTree.fromstring(response.content)
        if feed.tag != f"{{{_NS['atom']}}}feed":
            raise ValueError("Expected an arXiv Atom feed")
        return [_record(entry) for entry in feed.findall("atom:entry", _NS)]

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
        seen = set()
        with self._client() as client:
            while limit is None or len(seen) < limit:
                page_size = 100 if limit is None else min(100, limit - len(seen))
                page = self._page(client, {
                    "search_query": query,
                    "start": offset,
                    "max_results": page_size,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                })
                for record in page:
                    if record.source_id in seen or (since and record.paper_date < since):
                        continue
                    if record.paper_date > until:
                        continue
                    if not self.include_cross_list and record.raw["primary_category"] not in self.categories:
                        continue
                    seen.add(record.source_id)
                    yield record
                if len(page) < page_size:
                    break
                offset += len(page)

    def lookup_id(self, arxiv_id: str) -> SourceRecord | None:
        if not _ID.fullmatch(arxiv_id):
            return None
        with self._client() as client:
            records = self._page(client, {"id_list": arxiv_id, "max_results": 1})
        canonical = _VERSION.sub("", arxiv_id)
        return next((record for record in records if record.arxiv_id == canonical), None)

    def lookup_title(self, title: str) -> SourceRecord | None:
        title_key = normalize_title(title)
        if not title_key:
            return None
        phrase = " ".join(title.replace('"', " ").split())
        with self._client() as client:
            records = self._page(client, {"search_query": f'ti:"{phrase}"', "max_results": 50})
        return next((record for record in records if normalize_title(record.title) == title_key), None)
