"""Journal articles listed by ISSN in the Crossref REST API."""

import html
import re
from collections.abc import Iterator, Sequence
from datetime import date

import httpx

from paperglean.models import Bucket, SourceRecord

API_URL = "https://api.crossref.org"
PAGE_SIZE = 100
MAX_OFFSET = 10_000
DEFAULT_TYPES = ("journal-article",)
_TITLE = re.compile(r"<jats:title[^>]*>.*?</jats:title>", re.I | re.S)
_TAG = re.compile(r"<[^>]+>")


def strip_jats(value: str | None) -> str:
    """Plain text from a Crossref JATS abstract, without its "Abstract" heading."""
    if not value:
        return ""
    text = _TAG.sub(" ", _TITLE.sub(" ", value))
    return " ".join(html.unescape(text).split())


def _published(item: dict) -> date | None:
    for key in ("published-online", "published-print", "published", "issued"):
        parts = (item.get(key) or {}).get("date-parts") or [[]]
        parts = [int(part) for part in parts[0] if part is not None]
        if parts:
            return date(*(parts + [1] * (3 - len(parts)))[:3])
    return None


def _pdf_url(item: dict) -> str | None:
    for link in item.get("link") or ():
        if link.get("content-type") == "application/pdf" and link.get("URL"):
            return link["URL"]
    return None


def _author(author: dict) -> str:
    return " ".join(filter(None, (author.get("given"), author.get("family")))) or author.get("name", "")


class CrossrefAdapter:
    """Articles of one journal, newest first; records without an abstract are skipped."""

    def __init__(
        self, name: str, issn: str, *, source: str, types: Sequence[str] = DEFAULT_TYPES,
        client: httpx.Client, skipped: dict | None = None,
    ):
        self.name = name
        self.issn = issn
        self.source = source
        self.types = tuple(types)
        self.client = client
        self.skipped = {} if skipped is None else skipped

    def _record(self, item: dict, published: date) -> SourceRecord | None:
        title = " ".join(" ".join(item.get("title") or ()).split())
        abstract = strip_jats(item.get("abstract"))
        doi = item.get("DOI")
        if not title or not doi:
            return None
        if not abstract:
            self.skipped["skipped_no_abstract"] = self.skipped.get("skipped_no_abstract", 0) + 1
            return None
        return SourceRecord(
            source=self.source,
            source_id=doi,
            bucket=Bucket.JOURNAL,
            title=title,
            abstract=abstract,
            authors=tuple(name for name in map(_author, item.get("author") or ()) if name),
            paper_date=published,
            url=item.get("URL") or f"https://doi.org/{doi}",
            pdf_url=_pdf_url(item),
            doi=doi,
            venue=self.name,
            article_type=item.get("type"),
            raw={"publication_date": published.isoformat(), "issn": self.issn},
        )

    def fetch(self, *, since: date | None = None, limit: int | None = None) -> Iterator[SourceRecord]:
        if limit == 0:
            return
        filters = [f"type:{kind}" for kind in self.types]
        if since is not None:
            filters.append(f"from-pub-date:{since.isoformat()}")
        offset = count = 0
        while offset < MAX_OFFSET:
            response = self.client.get(f"{API_URL}/journals/{self.issn}/works", params={
                "filter": ",".join(filters), "sort": "published", "order": "desc",
                "rows": PAGE_SIZE, "offset": offset,
            })
            response.raise_for_status()
            page = response.json()["message"]
            items = page.get("items") or []
            for item in items:
                published = _published(item)
                if published is None or (since is not None and published < since):
                    continue
                record = self._record(item, published)
                if record is None:
                    continue
                yield record
                count += 1
                if limit is not None and count >= limit:
                    return
            offset += len(items)
            if len(items) < PAGE_SIZE or offset >= page.get("total-results", 0):
                return
