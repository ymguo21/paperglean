"""Accepted ICLR, ICML and NeurIPS submissions from OpenReview API v2."""

import re
from collections.abc import Iterator, Mapping
from datetime import date, datetime, timezone
from math import isfinite
from statistics import mean
from typing import Any
from urllib.parse import urljoin

import openreview
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from paperglean.models import Bucket, DecisionType, SourceRecord
from paperglean.papers.rate import MAX_RETRIES, USER_AGENT, pace_request, record_cooldown
from paperglean.sources.openreview_auth import API_URL, LOGIN_COMMAND, OpenReviewAuthError, cached_token
from paperglean.venues import VENUES

BASE_URL = "https://openreview.net"
_NAMES = {key: venue.name for key, venue in VENUES.items() if venue.source == "openreview"}
_RATING = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")
_RATING_FIELDS = ("rating", "recommendation", "overall_rating", "overall_assessment", "score")
_REVIEW_INVITATIONS = {"review", "official_review", "official review"}


class _PacedRetry(Retry):
    def is_retry(self, method, status_code, has_retry_after=False):
        return super().is_retry(method, status_code)

    def sleep(self, response=None):
        if response is not None:
            record_cooldown(API_URL, response.status, response.headers)
        pace_request(API_URL)


class _PacedAdapter(HTTPAdapter):
    def send(self, request, **kwargs):
        pace_request(request.url)
        response = super().send(request, **kwargs)
        record_cooldown(request.url, response.status_code, response.headers)
        return response


class _VenueClient(openreview.api.OpenReviewClient):
    def __init__(self, token: str):
        super().__init__(baseurl=API_URL, token=token)
        self._pace_session()

    def _pace_session(self):
        api_prefix = f"{API_URL}/"
        if isinstance(self.session.get_adapter(api_prefix), _PacedAdapter):
            return
        self.user_agent = self.headers["User-Agent"] = USER_AGENT
        self.session.mount(api_prefix, _PacedAdapter(max_retries=_PacedRetry(
            total=MAX_RETRIES, connect=0, read=0, other=0,
            allowed_methods={"GET"}, status_forcelist={429, 500, 502, 503, 504},
            raise_on_status=False, respect_retry_after_header=True,
        )))

    def get_profile(self, *args, **kwargs):
        self._pace_session()
        return super().get_profile(*args, **kwargs)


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


class OpenReviewAdapter:
    def __init__(
        self,
        venue_year_id: str,
        decision_types: Mapping[str, DecisionType] | None = None,
        *,
        rating_field: str | None = None,
        env: Mapping[str, str] | None = None,
    ):
        venue, year = venue_year_id.split("-")
        self.venue_year_id = venue_year_id
        self.venue = _NAMES[venue]
        self.year = int(year)
        self.venue_id = f"{self.venue}.cc/{year}/Conference"
        self.decision_types = decision_types or {}
        self.rating_field = rating_field
        self._client: openreview.api.OpenReviewClient | None = None

    @property
    def client(self) -> openreview.api.OpenReviewClient:
        if self._client is None:
            self._client = _VenueClient(cached_token())
        return self._client

    def _record(self, note: openreview.api.Note) -> SourceRecord | None:
        content = note.content or {}
        if _value(content, "venueid") != self.venue_id:
            return None
        title = _value(content, "title")
        if not title:
            return None
        raw_label = _value(content, "venue")
        decision_raw = raw_label if isinstance(raw_label, str) else None
        decision_type = self._decision_type(decision_raw)
        details = note.details or {}
        replies = details.get("replies") or []
        published = (
            datetime.fromtimestamp(note.pdate / 1000, timezone.utc).date()
            if note.pdate
            else date(self.year, 1, 1)
        )
        pdf = _value(content, "pdf")
        return SourceRecord(
            source="openreview",
            source_id=note.id,
            bucket=Bucket.CONFERENCE,
            title=title,
            abstract=_value(content, "abstract") or "",
            authors=tuple(_value(content, "authors") or ()),
            paper_date=published,
            url=f"{BASE_URL}/forum?id={note.id}",
            pdf_url=urljoin(BASE_URL, pdf) if pdf else f"{BASE_URL}/pdf?id={note.id}",
            doi=_value(content, "doi"),
            openreview_id=note.id,
            venue=self.venue,
            venue_year=self.year,
            decision_raw=decision_raw,
            decision_type=decision_type,
            rating_mean=_rating_mean(replies, self.rating_field),
        )

    def _decision_type(self, raw: str | None) -> DecisionType:
        if raw in self.decision_types:
            return self.decision_types[raw]
        if "*" in self.decision_types:
            return self.decision_types["*"]
        label = (raw or "").casefold()
        if "oral" in label:
            return DecisionType.ORAL
        if "spotlight" in label:
            return DecisionType.SPOTLIGHT
        return DecisionType.POSTER

    def fetch(
        self,
        *,
        since: date | None = None,
        limit: int | None = None,
    ) -> Iterator[SourceRecord]:
        filters = {"venueid": self.venue_id}
        offset = 0
        count = 0
        while limit is None or count < limit:
            page_size = 50 if limit is None else min(50, limit - count)
            try:
                notes = self.client.get_notes(
                    content=filters, details="replies", limit=page_size, offset=offset, sort="number:asc"
                )
            except openreview.OpenReviewException as error:
                details = error.args[0] if error.args and isinstance(error.args[0], dict) else {}
                status = details.get("status")
                if status in (401, 403) or details.get("name") in {"TokenExpiredError", "JsonWebTokenError"}:
                    raise OpenReviewAuthError(f"OpenReview rejected the cached session. {LOGIN_COMMAND}") from None
                suffix = f" (HTTP {status})" if type(status) is int else ""
                raise RuntimeError(f"OpenReview could not list papers for {self.venue_year_id}{suffix}.") from None
            except requests.RequestException as error:
                raise RuntimeError(f"OpenReview could not be reached ({type(error).__name__}).") from None
            for note in notes:
                record = self._record(note)
                if record is None or (since is not None and record.paper_date < since):
                    continue
                yield record
                count += 1
            if len(notes) < page_size:
                break
            offset += len(notes)

