"""Resolve seed IDs and exact titles to bibliographic metadata."""

import logging
import re
import time
from datetime import date, datetime, timezone
from functools import partial
from urllib.parse import urljoin
from xml.etree import ElementTree

import httpx

from paperflow.models import Bucket, SourceRecord
from paperflow.sources.arxiv import ArxivAdapter
from paperflow.store.db import normalize_title

log = logging.getLogger(__name__)

USER_AGENT = "paperflow/0.1"
OPENREVIEW_API = "https://api2.openreview.net"
OPENREVIEW_URL = "https://openreview.net"
S2_API = "https://api.semanticscholar.org/graph/v1"
S2_ATTEMPTS = 3
S2_RETRY_SECONDS = 5
_VENUE_ID = re.compile(r"^([A-Za-z]+)[^/]*/([0-9]{4})/")


def _value(content: dict, field: str):
    value = content.get(field)
    return value.get("value") if isinstance(value, dict) else value


def _pubmed_title(title: str) -> SourceRecord | None:
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    query = title.replace('"', " ")
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=12) as client:
        search = client.get(f"{base}/esearch.fcgi", params={
            "db": "pubmed", "term": f'"{query}"[Title]', "retmode": "json", "retmax": 8,
        })
        search.raise_for_status()
        ids = search.json()["esearchresult"]["idlist"]
        if not ids:
            return None
        response = client.get(f"{base}/efetch.fcgi", params={
            "db": "pubmed", "id": ",".join(ids), "retmode": "xml",
        })
        response.raise_for_status()
    expected = normalize_title(title)
    for item in ElementTree.fromstring(response.content).findall("PubmedArticle"):
        article = item.find("MedlineCitation/Article")
        if article is None or (headline := article.find("ArticleTitle")) is None:
            continue
        published_title = "".join(headline.itertext())
        abstract = " ".join("".join(part.itertext()) for part in article.findall("Abstract/AbstractText"))
        if normalize_title(published_title) != expected or not abstract:
            continue
        pmid = item.findtext("MedlineCitation/PMID")
        doi = item.findtext("PubmedData/ArticleIdList/ArticleId[@IdType='doi']")
        stamp = article.find("ArticleDate")
        if stamp is not None:
            published = date(int(stamp.findtext("Year")), int(stamp.findtext("Month")), int(stamp.findtext("Day")))
        else:
            year = article.findtext("Journal/JournalIssue/PubDate/Year")
            if year is None:
                continue
            published = date(int(year), 1, 1)
        return SourceRecord(
            source="pubmed", source_id=pmid, bucket=Bucket.JOURNAL,
            title=published_title, abstract=abstract,
            authors=tuple(
                author.findtext("CollectiveName") or " ".join(filter(None, (
                    author.findtext("ForeName"), author.findtext("LastName"),
                )))
                for author in article.findall("AuthorList/Author")
            ),
            paper_date=published, doi=doi, venue=article.findtext("Journal/Title"),
            url=f"https://doi.org/{doi}" if doi else f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        )
    return None


def _openreview_title(title: str) -> SourceRecord | None:
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=20) as client:
        response = client.get(f"{OPENREVIEW_API}/notes/search", params={
            "term": title, "content": "title", "source": "forum", "limit": 10,
        })
    response.raise_for_status()
    expected = normalize_title(title)
    for note in response.json().get("notes", []):
        content = note.get("content") or {}
        published_title = _value(content, "title") or ""
        abstract = _value(content, "abstract") or ""
        if normalize_title(published_title) != expected or not abstract:
            continue
        stamp = note.get("pdate") or note.get("cdate")
        venue_id = _value(content, "venueid") or ""
        event = _VENUE_ID.match(venue_id)
        pdf = _value(content, "pdf")
        return SourceRecord(
            source="openreview", source_id=note["id"], bucket=Bucket.CONFERENCE,
            title=published_title, abstract=abstract,
            authors=tuple(_value(content, "authors") or ()),
            paper_date=datetime.fromtimestamp(stamp / 1000, timezone.utc).date(),
            url=f"{OPENREVIEW_URL}/forum?id={note['id']}",
            pdf_url=urljoin(OPENREVIEW_URL, pdf) if pdf else None,
            openreview_id=note["id"],
            venue=event[1] if event else None,
            venue_year=int(event[2]) if event else None,
            decision_raw=_value(content, "venue"),
        )
    return None


def _semantic_scholar_title(title: str, api_key: str | None) -> SourceRecord | None:
    headers = {"User-Agent": USER_AGENT, **({"x-api-key": api_key} if api_key else {})}
    params = {"query": title, "fields": "title,abstract,authors,year,publicationDate,externalIds,venue,url"}
    with httpx.Client(headers=headers, timeout=20) as client:
        for attempt in range(S2_ATTEMPTS):
            response = client.get(f"{S2_API}/paper/search/match", params=params)
            if response.status_code != 429 or attempt == S2_ATTEMPTS - 1:
                break
            time.sleep(S2_RETRY_SECONDS)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    expected = normalize_title(title)
    for item in response.json().get("data", []):
        published_title = item.get("title") or ""
        abstract = item.get("abstract") or ""
        if normalize_title(published_title) != expected or not abstract:
            continue
        if item.get("publicationDate"):
            published = date.fromisoformat(item["publicationDate"])
        elif item.get("year"):
            published = date(int(item["year"]), 1, 1)
        else:
            continue
        ids = item.get("externalIds") or {}
        doi = ids.get("DOI")
        return SourceRecord(
            source="semantic_scholar", source_id=item["paperId"], bucket=Bucket.JOURNAL,
            title=published_title, abstract=abstract,
            authors=tuple(author["name"] for author in item.get("authors") or () if author.get("name")),
            paper_date=published, doi=doi, venue=item.get("venue") or None,
            url=f"https://doi.org/{doi}" if doi else item.get("url") or f"https://www.semanticscholar.org/paper/{item['paperId']}",
        )
    return None


def resolve_seed(
    ref: str, *, request_interval_seconds: float = 3, s2_api_key: str | None = None,
) -> SourceRecord | None:
    """Resolve an arXiv ID, or an exact title from arXiv, OpenReview, PubMed and Semantic Scholar in turn."""
    kind, _, value = ref.partition(":")
    adapter = ArxivAdapter(request_interval_seconds=request_interval_seconds)
    if kind == "arxiv":
        return adapter.lookup_id(value.strip())
    if kind != "title":
        return None
    title = value.strip()
    lookups = (
        ("arXiv", adapter.lookup_title),
        ("OpenReview", _openreview_title),
        ("PubMed", _pubmed_title),
        ("Semantic Scholar", partial(_semantic_scholar_title, api_key=s2_api_key)),
    )
    for name, lookup in lookups:
        try:
            if record := lookup(title):
                return record
        except httpx.HTTPStatusError as exc:
            log.debug("%s seed lookup returned HTTP %s", name, exc.response.status_code)
        except (httpx.HTTPError, ValueError, KeyError, TypeError, ElementTree.ParseError) as exc:
            log.debug("%s seed lookup failed with %s", name, type(exc).__name__)
    return None
