"""Search OpenReview forums and retrieve paper metadata and PDFs."""

import re
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from math import isfinite
from statistics import mean
from typing import Any
from urllib.parse import urlencode, urljoin

import httpx

from .errors import SourceError, source_errors
from .models import Bucket, SourceRecord
from .openreview_auth import API_URL, LOGIN_COMMAND, OpenReviewAuthError, cached_token
from .rate import retry_api_get, source_client
from .refs import arxiv_id
from .titles import normalize_title

BASE_URL = "https://openreview.net"
_RATING = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")
_RATING_FIELDS = ("rating", "recommendation", "overall_rating", "overall_assessment", "score")
_REVIEW_INVITATIONS = {"review", "official_review", "official review"}
_VENUE_ID = re.compile(r"^([A-Za-z]+)[^/]*/([0-9]{4})(?:/|$)")


def _value(content: Mapping[str, Any], field: str, default: Any = None) -> Any:
    value = content.get(field, default)
    return value.get("value", default) if isinstance(value, dict) else value


def _rating_mean(replies: list[dict[str, Any]], field: str | None = None) -> float | None:
    fields = (field, *_RATING_FIELDS) if field else _RATING_FIELDS
    ratings = []
    for reply in replies:
        if not isinstance(reply, dict):
            continue
        invitations = reply.get("invitations") or ()
        if not invitations and reply.get("invitation"):
            invitations = (reply["invitation"],)
        elif isinstance(invitations, str):
            invitations = (invitations,)
        if invitations and not any(
            isinstance(invitation, str) and invitation.rsplit("/", 1)[-1].casefold() in _REVIEW_INVITATIONS
            for invitation in invitations
        ):
            continue
        content = reply.get("content")
        if not isinstance(content, dict):
            continue
        for candidate in fields:
            value = _value(content, candidate)
            if isinstance(value, str):
                number = _RATING.match(value)
                value = number[1] if number else None
            if type(value) not in (str, int, float):
                continue
            try:
                rating = float(value)
            except (ValueError, OverflowError):
                continue
            if isfinite(rating):
                ratings.append(rating)
                break
    return mean(ratings) if ratings else None



def _notes(endpoint: str, params: dict) -> list[dict]:
    try:
        token = cached_token()
    except OpenReviewAuthError:
        token = None
    with source_errors("OpenReview"), source_client(timeout=20) as client:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        url = f"{API_URL}/notes{endpoint}"

        def get():
            response = client.get(url, params=params, headers=headers)
            if response.status_code in {401, 403}:
                if headers:
                    headers.clear()
                    response = client.get(url, params=params)
                elif not token:
                    status = response.status_code
                    raise SourceError(
                        "OpenReview", f"HTTP {status}. {LOGIN_COMMAND}", status,
                    )
            response.raise_for_status()
            return response

        return retry_api_get(get).json().get("notes", [])


def pdf_request(identifier: str) -> tuple[str, dict[str, str]]:
    """Return the API URL and authentication headers for a paper's PDF."""
    token = cached_token()
    return f"{API_URL}/pdf?{urlencode({'id': identifier})}", {"Authorization": f"Bearer {token}"}


def _record(note: dict) -> SourceRecord:
    content = note.get("content") or {}
    identifier = note.get("forum") or note["id"]
    stamp = note.get("pdate") or note.get("cdate")
    event = _VENUE_ID.match(_value(content, "venueid") or note.get("domain") or "")
    pdf = _value(content, "pdf")
    preprint = next((
        identifier for field in ("arxiv_id", "arxiv", "arxiv_url")
        if isinstance(value := _value(content, field), str) and (identifier := arxiv_id(value))
    ), None)
    return SourceRecord(
        source="openreview", source_id=identifier, bucket=Bucket.CONFERENCE,
        title=_value(content, "title") or "", abstract=_value(content, "abstract") or "",
        authors=tuple(_value(content, "authors") or ()),
        paper_date=datetime.fromtimestamp(stamp / 1000, UTC).date() if stamp else None,
        url=f"{BASE_URL}/forum?id={identifier}",
        pdf_url=urljoin(BASE_URL, pdf) if pdf else None,
        openreview_id=identifier, arxiv_id=preprint, doi=_value(content, "doi"),
        venue=event[1] if event else None,
        venue_year=int(event[2]) if event else None,
        decision_raw=_value(content, "venue"),
    )


def search(keywords: str) -> list[SourceRecord]:
    notes = _notes("/search", {"term": keywords, "source": "forum", "limit": 100})
    with source_errors("OpenReview"):
        return [record for note in notes if (record := _record(note)).title][:100]


def lookup_title(title: str) -> SourceRecord | None:
    notes = _notes("/search", {"term": title, "content": "title", "source": "forum", "limit": 10})
    expected = normalize_title(title)
    with source_errors("OpenReview"):
        for note in notes:
            content = note.get("content") or {}
            if normalize_title(_value(content, "title") or "") == expected and _value(content, "abstract"):
                record = _record(note)
                if record.paper_date:
                    return record
    return None


def lookup(identifier: str) -> SourceRecord | None:
    notes = _notes("", {"id": identifier})
    with source_errors("OpenReview"):
        return _record(notes[0]) if notes else None


def add_rating(record: SourceRecord) -> SourceRecord:
    notes = _notes("", {"id": record.openreview_id, "details": "replies"})
    with source_errors("OpenReview"):
        note = notes[0] if notes else {}
        replies = (note.get("details") or {}).get("replies") or []
        decision = _value(note.get("content") or {}, "venue") or record.decision_raw
        return replace(record, rating_mean=_rating_mean(replies), decision_raw=decision)
