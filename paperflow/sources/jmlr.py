"""JMLR's current RSS feed and historical volume listings."""

import re
from collections.abc import Iterator
from datetime import date
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin, urlsplit
from xml.etree import ElementTree

import httpx
from bs4 import BeautifulSoup

from paperflow.models import Bucket, SourceRecord
from paperflow.sources.arxiv_rate import arxiv_request_hooks

BASE_URL = "https://jmlr.org"
RSS_URL = f"{BASE_URL}/jmlr.xml"
VOLUMES_URL = f"{BASE_URL}/papers/"


def _jmlr_url(href: str) -> str:
    if not href:
        return ""
    return BASE_URL + urlsplit(urljoin(BASE_URL, href)).path


def _paper_date(value: str) -> date:
    if len(value) == 4 and value.isdecimal():
        return date(int(value), 1, 1)
    try:
        return date.fromisoformat(value.replace("/", "-"))
    except ValueError:
        return parsedate_to_datetime(value).date()


def _matches_since(published: str, since: date | None) -> bool:
    if since is None:
        return True
    if len(published) == 4 and published.isdecimal():
        return int(published) >= since.year
    return _paper_date(published) >= since


def _record(
    *, title: str, abstract: str, authors: tuple[str, ...], published: str, url: str, pdf_url: str
) -> SourceRecord:
    return SourceRecord(
        source="jmlr",
        source_id=urlsplit(url).path.removesuffix(".html").rsplit("/", 1)[-1],
        bucket=Bucket.JOURNAL,
        title=title,
        abstract=abstract,
        authors=authors,
        paper_date=_paper_date(published),
        url=url,
        pdf_url=pdf_url or None,
        venue="JMLR",
        raw={"publication_date": published},
    )


def _get(client: httpx.Client, url: str) -> str:
    response = client.get(url)
    response.raise_for_status()
    return response.text


def _current(client: httpx.Client, since: date | None, years: set[int]) -> Iterator[SourceRecord]:
    feed = ElementTree.fromstring(_get(client, RSS_URL))
    if feed.tag != "rss":
        raise ValueError("Expected the JMLR RSS feed")
    for item in feed.findall("./channel/item"):
        published = item.findtext("pubDate", "").strip()
        url = _jmlr_url(item.findtext("link", "").strip())
        title = " ".join(item.findtext("title", "").split())
        if not published or not title or not url:
            continue
        years.add(_paper_date(published).year)
        if _matches_since(published, since):
            yield _record(
                title=title,
                abstract=" ".join(item.findtext("description", "").split()),
                authors=tuple(name.strip() for name in item.findtext("author", "").split(",") if name.strip()),
                published=published,
                url=url,
                pdf_url=_jmlr_url(item.findtext("pdf", "").strip()),
            )


def _archive(
    client: httpx.Client, since: date | None, current_years: set[int]
) -> Iterator[SourceRecord]:
    catalog = BeautifulSoup(_get(client, VOLUMES_URL), "html.parser")
    volumes = []
    for link in catalog.select("a[href] > .volume"):
        year_match = re.search(r"\b(?:19|20)\d{2}\b", link.parent.parent.get_text(" ", strip=True))
        if year_match is None:
            continue
        year = int(year_match[0])
        if year not in current_years and (since is None or year >= since.year):
            volumes.append((year, urljoin(VOLUMES_URL, link.parent["href"])))
    for year, volume_url in sorted(volumes, reverse=True):
        volume = BeautifulSoup(_get(client, volume_url), "html.parser")
        for link in reversed(volume.find_all("a", string="abs", href=True)):
            url = _jmlr_url(link["href"])
            page = BeautifulSoup(_get(client, url), "html.parser")
            metadata = {
                meta["name"]: meta["content"] for meta in page.select("meta[name][content]")
            }
            title = metadata.get("citation_title")
            if not title:
                continue
            published = metadata.get("citation_publication_date", str(year))
            if not _matches_since(published, since):
                continue
            abstract = page.select_one("p.abstract")
            yield _record(
                title=title,
                abstract=abstract.get_text(" ", strip=True) if abstract else "",
                authors=tuple(meta["content"] for meta in page.select('meta[name="citation_author"][content]')),
                published=published,
                url=url,
                pdf_url=_jmlr_url(metadata.get("citation_pdf_url", "")),
            )


class JmlrAdapter:
    def __init__(self, *, request_interval_seconds: float = 3):
        self.request_interval = request_interval_seconds

    def fetch(
        self, *, since: date | None = None, limit: int | None = None
    ) -> Iterator[SourceRecord]:
        if limit == 0:
            return
        years = set()
        seen = set()
        with httpx.Client(
            headers={"User-Agent": "paperflow/0.1"}, follow_redirects=True, timeout=30,
            event_hooks=arxiv_request_hooks(self.request_interval),
        ) as client:
            for record in _current(client, since, years):
                if record.source_id not in seen:
                    seen.add(record.source_id)
                    yield record
                    if limit is not None and len(seen) >= limit:
                        return
            if since is not None and years and since.year >= max(years):
                return
            for record in _archive(client, since, years):
                if record.source_id not in seen:
                    seen.add(record.source_id)
                    yield record
                    if limit is not None and len(seen) >= limit:
                        return
