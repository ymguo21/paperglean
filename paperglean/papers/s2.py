"""Access Semantic Scholar's graph and recommendations APIs."""

import time
from dataclasses import replace
from datetime import date
from urllib.parse import quote

import httpx

from paperglean.models import Bucket, SourceRecord
from paperglean.papers.errors import source_errors
from paperglean.papers.rate import USER_AGENT, s2_request_hooks
from paperglean.papers.refs import Ref, unversioned
from paperglean.store.db import normalize_title

S2_BASE = "https://api.semanticscholar.org"
GRAPH = f"{S2_BASE}/graph/v1"
RECOMMENDATIONS = f"{S2_BASE}/recommendations/v1"
FIELDS = "paperId,title,abstract,authors,year,publicationDate,externalIds,venue,url,openAccessPdf,citationCount"
S2_RETRIES = 3
S2_RETRY_SECONDS = 5
_PREFIXES = {"arxiv": "ARXIV", "doi": "DOI", "pmid": "PMID"}


def graph_id(ref: Ref) -> str | None:
    if ref.kind == "s2":
        return ref.value
    if ref.kind in _PREFIXES:
        value = unversioned(ref.value) if ref.kind == "arxiv" else ref.value
        return f"{_PREFIXES[ref.kind]}:{value}"
    return None


def record_id(record: SourceRecord) -> str | None:
    return record.s2_id or next((
        graph_id(Ref(kind, value)) for kind, value in (
            ("arxiv", record.arxiv_id), ("doi", record.doi), ("pmid", record.pmid),
        ) if value
    ), None)


def _request(method: str, url: str, api_key: str | None, *, missing_ok: bool = False, **kwargs):
    headers = {"User-Agent": USER_AGENT, **({"x-api-key": api_key} if api_key else {})}
    with source_errors("Semantic Scholar", key_hint=not api_key), httpx.Client(
        headers=headers, timeout=30, event_hooks=s2_request_hooks(),
    ) as client:
        for attempt in range(S2_RETRIES + 1):
            response = client.request(method, url, **kwargs)
            if response.status_code != 429 or attempt == S2_RETRIES:
                break
            time.sleep(S2_RETRY_SECONDS)
        if missing_ok and response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()


def _pdf(item: dict) -> str | None:
    return (item.get("openAccessPdf") or {}).get("url") or None


def _record(item: dict, *, seed: bool = False) -> SourceRecord:
    paper_id = item["paperId"]
    published = date.fromisoformat(item["publicationDate"]) if item.get("publicationDate") else None
    year = item.get("year")
    if seed and published is None and year:
        published = date(int(year), 1, 1)
    ids = item.get("externalIds") or {}
    doi = ids.get("DOI")
    url = item.get("url") or f"https://www.semanticscholar.org/paper/{paper_id}"
    pdf = _pdf(item)
    return SourceRecord(
        source="semantic_scholar", source_id=paper_id, bucket=Bucket.JOURNAL,
        title=item.get("title") or "", abstract=item.get("abstract") or "",
        authors=tuple(author["name"] for author in item.get("authors") or () if author.get("name")),
        paper_date=published, venue_year=int(year) if year else None,
        arxiv_id=ids.get("ArXiv"), doi=doi, pmid=ids.get("PubMed"), s2_id=paper_id,
        venue=item.get("venue") or None, url=f"https://doi.org/{doi}" if doi else url, pdf_url=pdf,
        citation_count=item.get("citationCount"), raw={"pmcid": ids.get("PubMedCentral"), "s2_pdf": pdf},
    )


def search(keywords: str, since: int | None, api_key: str | None) -> list[SourceRecord]:
    params = {"query": keywords, "limit": 100, "fields": FIELDS}
    if since is not None:
        params["year"] = f"{since:04}-"
    data = _request("GET", f"{GRAPH}/paper/search", api_key, params=params)
    with source_errors("Semantic Scholar"):
        return [_record(item) for item in data.get("data", [])[:100]]


def lookup(identifier: str, api_key: str | None) -> SourceRecord | None:
    item = _request(
        "GET", f"{GRAPH}/paper/{quote(identifier, safe=':')}", api_key,
        params={"fields": FIELDS},
    )
    with source_errors("Semantic Scholar"):
        return _record(item) if item else None


def lookup_title(title: str, api_key: str | None, *, for_seed: bool = True) -> SourceRecord | None:
    data = _request(
        "GET", f"{GRAPH}/paper/search/match", api_key,
        params={"query": title, "fields": FIELDS}, missing_ok=True,
    )
    expected = normalize_title(title)
    with source_errors("Semantic Scholar"):
        for item in (data or {}).get("data", []):
            if normalize_title(item.get("title") or "") != expected:
                continue
            record = _record(item, seed=for_seed)
            if not for_seed or (record.abstract and record.paper_date):
                return record
    return None


def related(identifier: str, kind: str, api_key: str | None) -> list[SourceRecord]:
    data = _request(
        "GET", f"{GRAPH}/paper/{quote(identifier, safe=':')}/{kind}", api_key,
        params={"limit": 1000, "fields": FIELDS},
    )
    field = "citingPaper" if kind == "citations" else "citedPaper"
    with source_errors("Semantic Scholar"):
        return [
            _record(paper) for item in data.get("data", [])[:1000]
            if (paper := item.get(field)) and paper.get("paperId")
        ]


def similar(positive: list[str], negative: list[str], api_key: str | None) -> list[SourceRecord]:
    data = _request(
        "POST", f"{RECOMMENDATIONS}/papers", api_key, params={"limit": 100, "fields": FIELDS},
        json={"positivePaperIds": positive, "negativePaperIds": negative},
    )
    with source_errors("Semantic Scholar"):
        return [_record(item) for item in data.get("recommendedPapers", [])[:100]]


def enrich(records: list[SourceRecord], api_key: str | None) -> list[SourceRecord]:
    by_record = [
        [graph_id(Ref(kind, value)) for kind, value in (
            ("arxiv", record.arxiv_id), ("doi", record.doi), ("pmid", record.pmid),
        ) if value] if not record.s2_id else []
        for record in records
    ]
    ids = list(dict.fromkeys(identifier for row in by_record for identifier in row))
    if not ids:
        return records
    items = _request(
        "POST", f"{GRAPH}/paper/batch", api_key,
        params={"fields": "paperId,citationCount,externalIds,venue,openAccessPdf"}, json={"ids": ids},
    )
    with source_errors("Semantic Scholar"):
        if not isinstance(items, list) or len(items) != len(ids):
            raise ValueError("Invalid batch response")
        matches = dict(zip(ids, items, strict=True))
        result = []
        for record, identifiers in zip(records, by_record, strict=True):
            item = next((matches[identifier] for identifier in identifiers if matches[identifier]), None)
            if item is None:
                result.append(record)
                continue
            external = item.get("externalIds") or {}
            pdf = _pdf(item)
            result.append(replace(
                record, s2_id=item.get("paperId"), arxiv_id=record.arxiv_id or external.get("ArXiv"),
                doi=record.doi or external.get("DOI"), pmid=record.pmid or external.get("PubMed"),
                venue=record.venue or item.get("venue") or None,
                citation_count=item.get("citationCount"), pdf_url=record.pdf_url or pdf,
                raw={**record.raw, "pmcid": record.raw.get("pmcid") or external.get("PubMedCentral"), "s2_pdf": pdf},
            ))
    return result
