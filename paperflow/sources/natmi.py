"""Nature Machine Intelligence's article archive."""

from collections.abc import Iterator, Sequence
from datetime import date
from urllib.parse import urljoin, urlsplit

import feedparser
import httpx
from bs4 import BeautifulSoup

from paperflow.models import Bucket, SourceRecord
from paperflow.sources.arxiv_rate import arxiv_request_hooks

BASE_URL = "https://www.nature.com"
ARTICLES_URL = f"{BASE_URL}/natmachintell/articles"
RSS_URL = f"{BASE_URL}/natmachintell.rss"


class NatmiAdapter:
    def __init__(
        self, article_types: Sequence[str] = ("Article",), *, issn: str | None = None,
        request_interval_seconds: float = 3,
    ):
        self.article_types = {article_type.casefold() for article_type in article_types}
        self.issn = issn
        self.request_interval = request_interval_seconds

    def _client(self) -> httpx.Client:
        return httpx.Client(
            headers={"User-Agent": "paperflow/0.1"}, follow_redirects=True, timeout=30,
            event_hooks=arxiv_request_hooks(self.request_interval),
        )

    def fetch(
        self, *, since: date | None = None, limit: int | None = None
    ) -> Iterator[SourceRecord]:
        if not self.article_types or limit == 0:
            return
        if self.issn:
            yield from self._feed_and_archive(since, limit)
            return
        url = f"{ARTICLES_URL}?sort=PubDate"
        if self.article_types == {"article"}:
            url += "&type=article"
        seen = set()
        with self._client() as client:
            while url:
                response = client.get(url)
                response.raise_for_status()
                page = BeautifulSoup(response.text, "html.parser")
                cards = page.select("article:has([data-test='article.type'])")
                if not cards:
                    raise ValueError(f"No article cards found in the Nature MI listing at {url}")
                for card in cards:
                    kind = card.select_one("[data-test='article.type']").get_text(" ", strip=True)
                    publication = card.select_one("time[datetime]")
                    link = card.select_one("a.c-card__link[href]")
                    if publication is None or link is None:
                        continue
                    paper_date = date.fromisoformat(publication["datetime"][:10])
                    if since is not None and paper_date < since:
                        return
                    if kind.casefold() not in self.article_types:
                        continue
                    paper_url = urljoin(url, link["href"])
                    if paper_url in seen:
                        continue
                    yield self._paper(client, paper_url, paper_date, kind)
                    seen.add(paper_url)
                    if limit is not None and len(seen) >= limit:
                        return
                next_page = page.select_one("[data-test='page-next'] a[href]")
                url = urljoin(url, next_page["href"]) if next_page else ""

    def _feed_and_archive(self, since: date | None, limit: int | None) -> Iterator[SourceRecord]:
        with self._client() as client:
            seen = set()
            feed = client.get(RSS_URL)
            feed.raise_for_status()
            entries = feedparser.parse(feed.content).entries
            for entry in entries:
                stamp = entry.get("published_parsed") or entry.get("updated_parsed")
                if not stamp or not entry.get("link"):
                    continue
                published = date(*stamp[:3])
                if since and published < since:
                    continue
                url = entry.link.split("?")[0]
                record = self._paper(client, url, published, None)
                if record and record.source_id not in seen:
                    seen.add(record.source_id)
                    yield record
                    if limit is not None and len(seen) >= limit:
                        return
            offset = 0
            while True:
                filters = ["type:journal-article"]
                if since:
                    filters.append(f"from-pub-date:{since.isoformat()}")
                response = client.get(f"https://api.crossref.org/journals/{self.issn}/works", params={
                    "filter": ",".join(filters), "sort": "published", "order": "desc",
                    "rows": 100, "offset": offset,
                })
                response.raise_for_status()
                page = response.json()["message"]
                for item in page["items"]:
                    doi = item["DOI"]
                    if doi in seen or not doi.startswith("10.1038/"):
                        continue
                    parts = (item.get("published-online") or item["published"])["date-parts"][0]
                    published = date(*(parts + [1] * (3 - len(parts))))
                    if since and published < since:
                        continue
                    url = f"{BASE_URL}/articles/{doi.split('/', 1)[1]}"
                    record = self._paper(client, url, published, None)
                    if record and record.source_id not in seen:
                        seen.add(record.source_id)
                        yield record
                        if limit is not None and len(seen) >= limit:
                            return
                count = len(page["items"])
                offset += count
                if count < 100 or offset >= page["total-results"] or offset >= 10_000:
                    return

    def _paper(
        self, client: httpx.Client, url: str, paper_date: date, article_type: str | None,
    ) -> SourceRecord | None:
        response = client.get(url)
        response.raise_for_status()
        page = BeautifulSoup(response.text, "html.parser")
        metadata = {meta["name"]: meta["content"] for meta in page.select("meta[name][content]")}
        if article_type is None:
            label = page.select_one("[data-test='article-category']")
            article_type = metadata.get("citation_article_type") or (label.get_text(strip=True) if label else "")
            if not article_type and metadata.get("dc.type") == "OriginalPaper":
                article_type = "Article"
            if article_type.casefold() not in self.article_types:
                return None
            if published := metadata.get("citation_online_date"):
                paper_date = date.fromisoformat(published[:10].replace("/", "-"))
        title = metadata.get("citation_title")
        if not title:
            raise ValueError(f"No citation title found for Nature MI article {url}")
        abstract = page.select_one("section[data-title='Abstract'] .c-article-section__content, #Abs1-content")
        doi = metadata.get("citation_doi")
        return SourceRecord(
            source="natmi",
            source_id=doi or urlsplit(url).path.rsplit("/", 1)[-1],
            bucket=Bucket.JOURNAL,
            title=title,
            abstract=abstract.get_text(" ", strip=True) if abstract else metadata.get("dc.description", ""),
            authors=tuple(meta["content"] for meta in page.select('meta[name="citation_author"][content]')),
            paper_date=paper_date,
            url=url,
            pdf_url=urljoin(url, metadata["citation_pdf_url"]) if metadata.get("citation_pdf_url") else f"{url}.pdf",
            doi=doi,
            venue="Nature Machine Intelligence",
            article_type=article_type,
            raw={"publication_date": paper_date.isoformat(), "article_type": article_type},
        )
