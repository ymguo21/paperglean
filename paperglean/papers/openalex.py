"""Search and look up works in OpenAlex, and list their open-access PDF locations.

Requests carry no email address or user identity; an optional OPENALEX_API_KEY goes in the
`api_key` query parameter.
"""

from datetime import date
from urllib.parse import quote

import httpx

from .errors import source_errors
from .models import Bucket, SourceRecord
from .rate import api_get, source_client
from .refs import arxiv_id, unversioned
from .titles import normalize_title

API_URL = "https://api.openalex.org"
WORKS = f"{API_URL}/works"
_FIELDS = "id,doi,title,display_name,best_oa_location,primary_location,locations"
_RECORD_FIELDS = (
    "id,doi,title,display_name,publication_date,publication_year,authorships,abstract_inverted_index,"
    "best_oa_location,primary_location,locations"
)
_TITLE_RESULTS = 10
_SEARCH_RESULTS = 100
_DOI_PREFIX = "https://doi.org/"
_ARXIV_DOI = "10.48550/arxiv."


def _params(api_key: str | None, fields: str = _FIELDS, **params) -> dict:
    return {**params, "select": fields, **({"api_key": api_key} if api_key else {})}


def work_id(value: str | None) -> str | None:
    """The short work ID (`W123`) from an OpenAlex ID or URL."""
    if not isinstance(value, str) or not value:
        return None
    identifier = value.rstrip("/").rsplit("/", 1)[-1].upper()
    return identifier if identifier.startswith("W") and identifier[1:].isdigit() else None


def abstract(inverted: object) -> str:
    """Rebuild an abstract from OpenAlex's inverted index (word -> positions)."""
    if not isinstance(inverted, dict):
        return ""
    words = {
        position: word for word, positions in inverted.items() if isinstance(positions, list)
        for position in positions if isinstance(position, int)
    }
    return " ".join(words[position] for position in sorted(words))


def _arxiv(work: dict, doi: str | None) -> str | None:
    """The arXiv ID from an arXiv DOI or an arXiv landing page or PDF location, without its version."""
    candidates = [doi[len(_ARXIV_DOI):]] if doi and doi.casefold().startswith(_ARXIV_DOI) else []
    for location in (work.get("primary_location"), *(work.get("locations") or [])):
        if isinstance(location, dict):
            candidates += [location.get("landing_page_url"), location.get("pdf_url")]
    found = next((identifier for value in candidates if isinstance(value, str) and (identifier := arxiv_id(value))), None)
    return unversioned(found) if found else None


def to_record(work: dict) -> SourceRecord:
    """A `SourceRecord` from an OpenAlex work with the fields `_RECORD_FIELDS` selects."""
    identifier = work_id(work.get("id"))
    if identifier is None:
        raise ValueError("OpenAlex work without an ID")
    doi = work.get("doi") or None
    if isinstance(doi, str):
        doi = doi.removeprefix(_DOI_PREFIX)
    published = date.fromisoformat(work["publication_date"]) if work.get("publication_date") else None
    year = work.get("publication_year")
    source = (work.get("primary_location") or {}).get("source") or {}
    best = work.get("best_oa_location") or {}
    return SourceRecord(
        source="openalex", source_id=identifier, bucket=Bucket.JOURNAL, openalex_id=identifier,
        title=work.get("title") or work.get("display_name") or "",
        abstract=abstract(work.get("abstract_inverted_index")),
        authors=tuple(
            name for authorship in work.get("authorships") or ()
            if isinstance(authorship, dict) and (name := (authorship.get("author") or {}).get("display_name"))
        ),
        paper_date=published, venue_year=int(year) if year and published is None else None,
        doi=doi, arxiv_id=_arxiv(work, doi), venue=source.get("display_name") or None,
        url=f"https://doi.org/{doi}" if doi else f"https://openalex.org/{identifier}",
        pdf_url=best.get("pdf_url") or None,
    )


def _client() -> httpx.Client:
    return source_client(timeout=30)


def search(keywords: str, since: int | None, api_key: str | None) -> list[SourceRecord]:
    """Works matching the keywords, most relevant first; `since` filters by publication year in OpenAlex."""
    params = {"search": keywords, "per-page": _SEARCH_RESULTS}
    if since is not None:
        params["filter"] = f"from_publication_date:{since:04}-01-01"
    with source_errors("OpenAlex"), _client() as client:
        response = api_get(client, WORKS, params=_params(api_key, _RECORD_FIELDS, **params))
        return [to_record(work) for work in response.json()["results"][:_SEARCH_RESULTS] if isinstance(work, dict)]


def _work(path: str, api_key: str | None) -> SourceRecord | None:
    with source_errors("OpenAlex"), _client() as client:
        try:
            response = api_get(client, f"{WORKS}/{path}", params=_params(api_key, _RECORD_FIELDS))
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            raise
        return to_record(response.json())


def lookup(identifier: str, api_key: str | None) -> SourceRecord | None:
    """The work with this OpenAlex ID (`W123`), or None."""
    return _work(identifier, api_key)


def lookup_doi(doi: str, api_key: str | None) -> SourceRecord | None:
    return _work(f"doi:{quote(doi, safe='/()')}", api_key)


def lookup_title(title: str, api_key: str | None) -> SourceRecord | None:
    """A work whose normalized title matches exactly and that has an abstract and a publication date."""
    expected = normalize_title(title)
    if not expected:
        return None
    params = _params(api_key, _RECORD_FIELDS, search=title, **{"per-page": _TITLE_RESULTS})
    with source_errors("OpenAlex"), _client() as client:
        works = api_get(client, WORKS, params=params).json()["results"]
        for work in works:
            if not isinstance(work, dict):
                continue
            if normalize_title(work.get("title") or work.get("display_name") or "") != expected:
                continue
            found = to_record(work)
            if found.abstract and found.paper_date:
                return found
    return None


def work_doi(record: SourceRecord) -> str | None:
    """The record's DOI, or the DataCite DOI arXiv assigns when only an arXiv ID is known."""
    if record.doi:
        return record.doi
    if record.arxiv_id:
        return f"10.48550/arXiv.{unversioned(record.arxiv_id)}"
    return None


def find_work(client: httpx.Client, record: SourceRecord, api_key: str | None) -> dict | None:
    """Return the OpenAlex work for a record by OpenAlex ID or DOI, else by exact title; None when absent."""
    doi = work_doi(record)
    path = record.openalex_id or (f"doi:{quote(doi, safe='/()')}" if doi else None)
    with source_errors("OpenAlex"):
        if path:
            try:
                response = api_get(client, f"{WORKS}/{path}", params=_params(api_key))
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    return None
                raise
            work = response.json()
            if not isinstance(work, dict):
                raise ValueError("Expected an OpenAlex work")
            return work
        expected = normalize_title(record.title or "")
        if not expected:
            return None
        response = api_get(client, WORKS, params=_params(api_key, search=record.title, **{"per-page": _TITLE_RESULTS}))
        return next((
            item for item in response.json()["results"]
            if isinstance(item, dict) and normalize_title(item.get("title") or item.get("display_name") or "") == expected
        ), None)


def pdf_urls(work: dict) -> list[str]:
    """PDF URLs in preference order: best open-access location, primary location, then every location."""
    locations = [work.get("best_oa_location"), work.get("primary_location"), *(work.get("locations") or [])]
    urls = (location.get("pdf_url") for location in locations if isinstance(location, dict))
    return list(dict.fromkeys(url for url in urls if isinstance(url, str) and url.startswith(("http://", "https://"))))
