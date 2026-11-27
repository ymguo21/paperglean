"""Find a work in OpenAlex and list its open-access PDF locations.

Requests carry no email address or user identity; an optional OPENALEX_API_KEY goes in the
`api_key` query parameter.
"""

from urllib.parse import quote

import httpx

from .errors import source_errors
from .models import SourceRecord
from .rate import api_get
from .refs import unversioned
from .titles import normalize_title

API_URL = "https://api.openalex.org"
WORKS = f"{API_URL}/works"
_FIELDS = "id,doi,title,display_name,best_oa_location,primary_location,locations"
_TITLE_RESULTS = 10


def _params(api_key: str | None, **params) -> dict:
    return {**params, "select": _FIELDS, **({"api_key": api_key} if api_key else {})}


def work_doi(record: SourceRecord) -> str | None:
    """The record's DOI, or the DataCite DOI arXiv assigns when only an arXiv ID is known."""
    if record.doi:
        return record.doi
    if record.arxiv_id:
        return f"10.48550/arXiv.{unversioned(record.arxiv_id)}"
    return None


def find_work(client: httpx.Client, record: SourceRecord, api_key: str | None) -> dict | None:
    """Return the OpenAlex work for a record by DOI, or by exact title when it has no DOI; None when absent."""
    with source_errors("OpenAlex"):
        if doi := work_doi(record):
            try:
                response = api_get(client, f"{WORKS}/doi:{quote(doi, safe='/()')}", params=_params(api_key))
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
