from datetime import date
from email.utils import formatdate
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import httpx
import jwt
import pytest
import respx
from urllib3 import HTTPResponse, HTTPSConnectionPool

from fixtures.extract.make_pdf import make_pdf
from paperglean.config import load_settings
from paperglean.models import Bucket, SourceRecord
from paperglean.papers import arxiv, openalex, openreview as openreview_papers, rate, s2
from paperglean.papers.errors import SourceError
from paperglean.papers.fulltext import documents, http_client, is_transient
from paperglean.paths import shared_paths
from paperglean.papers import openreview_auth
from paperglean.sources import jmlr, natmi, openreview, pmlr


def schedule(service):
    return float((shared_paths().directory / f"{service}.lock").read_text())


@pytest.mark.parametrize(("service", "first", "second", "interval"), [
    ("arxiv_api", arxiv.API_URL, arxiv.API_URL, 5),
    ("arxiv_web", "https://arxiv.org/abs/1", "https://www.arxiv.org/pdf/1", 20),
    ("s2", s2.GRAPH, s2.RECOMMENDATIONS, 1.5),
    ("openalex", f"{openalex.WORKS}/doi:10.1/a", openalex.WORKS, 0.2),
    ("openreview", f"{openreview.API_URL}/notes", f"{openreview.API_URL}/pdf", 1),
    ("journals", jmlr.BASE_URL, pmlr.CATALOG_URL, 1),
    ("journals", natmi.BASE_URL, "https://api.crossref.org/journals/1234-5678/works", 1),
])
def test_pacing_by_request_host(source_clock, service, first, second, interval):
    first, second = str(httpx.URL(first)), str(httpx.URL(second))
    unknown = "https://publisher.example/file.pdf"
    with respx.mock as router, rate.source_client() as client:
        for url in {first, second, unknown}:
            router.get(url).respond(200)
        start = source_clock.now
        client.get(first)
        assert schedule(service) == pytest.approx(start + interval)
        client.get(unknown)
        assert source_clock.waits == []
        client.get(second)
        assert source_clock.waits == pytest.approx([interval])
        assert schedule(service) == pytest.approx(start + 2 * interval)
        assert all(call.request.headers["User-Agent"] == rate.USER_AGENT for call in router.calls)
    assert {path.stem for path in shared_paths().directory.glob("*.lock")} == {service}


@pytest.mark.parametrize(("header", "seconds"), [("17", 17), (formatdate(130, usegmt=True), 30), (None, 5)])
def test_http_cooldown_is_shared_and_only_moves_later(source_clock, header, seconds):
    url = f"{openreview.API_URL}/pdf"
    response_headers = {"Retry-After": header} if header else {}
    with respx.mock as router, rate.source_client() as downloader, openreview_auth._client() as auth_client:
        router.get(url).respond(503, headers=response_headers)
        login = router.post(f"{openreview.API_URL}/login").respond(200)
        assert downloader.get(url).status_code == 503
        assert schedule("openreview") == 100 + seconds
        rate.record_cooldown(httpx.URL(url), 429, httpx.Headers({"Retry-After": "1"}))
        assert schedule("openreview") == 100 + seconds
        auth_client.post("/login")
        assert login.calls.last.request.headers["User-Agent"] == rate.USER_AGENT
        assert source_clock.waits == [seconds]


@pytest.mark.parametrize(("service", "url", "seconds"), [
    ("s2", s2.GRAPH, 5),
    ("openreview", f"{openreview.API_URL}/notes", 5),
    ("openalex", openalex.WORKS, 2),
    ("journals", jmlr.BASE_URL, 5),
    ("arxiv_api", arxiv.API_URL, 60),
    ("arxiv_web", "https://arxiv.org/html/1", 60),
    ("venue_paced", "https://plugin.example/list", rate.DEFAULT_COOLDOWN),
])
def test_cooldown_without_retry_after_depends_on_the_service(source_clock, service, url, seconds):
    if service == "venue_paced":
        rate.register_service(service, ["plugin.example"], 2.0)
    with respx.mock as router, rate.source_client() as client:
        router.get(url).respond(429)
        assert client.get(url).status_code == 429
    assert schedule(service) == source_clock.now + seconds


@pytest.mark.parametrize(("status", "headers", "seconds"), [
    (429, {"RateLimit-Reset": "42"}, 42),
    (429, {"RateLimit-Reset": "42", "Retry-After": "7"}, 7),
    (429, {"RateLimit-Reset": "1795852060"}, 5),
    (503, {"RateLimit-Reset": "42"}, 5),
])
def test_a_429_waits_for_the_rate_limit_window(source_clock, status, headers, seconds):
    url = f"{openreview.API_URL}/notes"
    with respx.mock as router, rate.source_client() as client:
        router.get(url).respond(status, headers=headers)
        client.get(url)
    assert schedule("openreview") == source_clock.now + seconds


@pytest.mark.parametrize("url", [arxiv.API_URL, "https://arxiv.org/html/1"])
def test_arxiv_403_pauses_both_hosts(source_clock, url, caplog):
    with respx.mock as router, rate.source_client() as client:
        route = router.get(url).respond(403)
        with pytest.raises(rate.PacingError) as error:
            client.get(url)
        assert error.value.status == 403 and is_transient(error.value)
        assert schedule("arxiv_api") == schedule("arxiv_web") == source_clock.now + 21600
        for blocked_url in (arxiv.API_URL, "https://www.arxiv.org/pdf/1"):
            with pytest.raises(rate.PacingError, match="retry later"):
                client.get(blocked_url)
        assert route.call_count == 1
    assert source_clock.waits == []
    assert "Pausing arXiv API and website requests" in caplog.text


def test_documents_skips_a_long_arxiv_cooldown_without_retrying_pdf(source_clock):
    identifier = "2412.00001"
    venue_url = "https://publisher.example/paper.pdf"
    record = SourceRecord(
        source="fixture", source_id=identifier, bucket=Bucket.ARXIV, title="Offline paper",
        abstract="", authors=(), paper_date=date(2024, 12, 1), url=venue_url, arxiv_id=identifier,
        raw={"venue_pdf": venue_url},
    )
    settings = load_settings()
    failures = {}
    with respx.mock as router, http_client(settings) as client:
        html = router.get(f"https://arxiv.org/html/{identifier}").respond(503, headers={"Retry-After": "301"})
        arxiv_pdf = router.get(f"https://arxiv.org/pdf/{identifier}").respond(200)
        publisher_pdf = router.get(venue_url).respond(200, content=make_pdf())
        versions = documents(client, record, settings, failures, route="ml")
        assert next(versions).source == "venue_pdf"
        versions.close()
    assert html.call_count == publisher_pdf.call_count == 1
    assert not arxiv_pdf.called
    assert all(is_transient(failures[step]) for step in ("arxiv_html", "arxiv_pdf"))
    assert source_clock.waits == []


@pytest.mark.parametrize(("status", "calls", "waits"), [(503, 3, [8, 8]), (404, 1, [])])
def test_api_get_retries_only_retryable_errors(status, calls, waits, source_clock):
    with respx.mock as router, rate.source_client() as client:
        route = router.get(s2.GRAPH).respond(status, headers={"Retry-After": "8"})
        with pytest.raises(httpx.HTTPStatusError) as error:
            rate.api_get(client, s2.GRAPH)
        assert error.value.response.status_code == status
        assert route.call_count == calls
    assert source_clock.waits == waits


def test_s2_post_records_cooldown_without_retrying(source_clock):
    with respx.mock as router:
        route = router.post(s2.RECOMMENDATIONS).respond(503, headers={"Retry-After": "8"})
        with pytest.raises(SourceError, match="HTTP 503"):
            s2._request("POST", s2.RECOMMENDATIONS, None)
        assert route.call_count == 1
    assert schedule("s2") == source_clock.now + 8
    assert source_clock.waits == []


def test_openreview_auth_fallback_keeps_one_retry_budget(monkeypatch, source_clock):
    monkeypatch.setattr(openreview_papers, "cached_token", lambda: "offline-token")
    with respx.mock as router:
        route = router.get(f"{openreview.API_URL}/notes").mock(side_effect=[
            httpx.Response(503), httpx.Response(401), httpx.Response(503), httpx.Response(503),
        ])
        with pytest.raises(SourceError, match="HTTP 503"):
            openreview_papers._notes("", {})
    assert [bool(call.request.headers.get("Authorization")) for call in route.calls] == [True, True, False, False]
    assert source_clock.waits == [5, 1, 5]


@pytest.mark.parametrize("entries_returned", [0, 1])
def test_arxiv_retries_an_incomplete_feed_before_total_results(source_clock, entries_returned):
    feed = Path(__file__).with_name("fixtures").joinpath("sources/arxiv.xml").read_text()
    total = '<opensearch:totalResults xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">2</opensearch:totalResults>'
    feed = feed.replace("</feed>", total + "</feed>")
    incomplete = ElementTree.fromstring(feed)
    for entry in incomplete.findall("{http://www.w3.org/2005/Atom}entry")[entries_returned:]:
        incomplete.remove(entry)
    with respx.mock as router:
        route = router.get(url__startswith=arxiv.API_URL).mock(side_effect=[
            httpx.Response(200, content=ElementTree.tostring(incomplete)), httpx.Response(200, text=feed),
        ])
        papers = list(arxiv.ArxivAdapter().fetch())
    assert [paper.arxiv_id for paper in papers] == ["1706.03762", "1706.03999"]
    assert [call.request.url.params["start"] for call in route.calls] == ["0", "0"]
    assert source_clock.waits == [5]


@pytest.mark.parametrize(("statuses", "waits"), [
    ([503, 429, 200], [1, 7, 7]), ([429, 429, 429], [1, 7, 7]), ([404], [1]), ([413], [1]),
])
def test_openreview_sdk_paces_profile_and_note_retries(monkeypatch, source_clock, statuses, waits):
    token = jwt.encode({"id": "~Test_User1"}, "offline-key-used-only-for-testing")
    monkeypatch.setattr(openreview, "cached_token", lambda: token)
    replies = iter([200, *statuses])
    attempts = []

    def make_request(pool, connection, method, url, *args, headers, **kwargs):
        assert headers["User-Agent"] == rate.USER_AGENT
        assert method == "GET"
        attempts.append(url.split("?")[0])
        status = next(replies)
        payload = b'{"profiles": [], "notes": [], "status": 429}'
        return HTTPResponse(
            status=status, body=BytesIO(payload), preload_content=False,
            headers={"Content-Type": "application/json", "Content-Length": str(len(payload)), "Retry-After": "7"},
        )

    monkeypatch.setattr(HTTPSConnectionPool, "_make_request", make_request)
    adapter = openreview.OpenReviewAdapter("ICLR", 2026)
    if statuses[-1] == 200:
        assert list(adapter.fetch()) == []
    else:
        with pytest.raises(RuntimeError, match="could not list papers"):
            list(adapter.fetch())
    retry = adapter.client.session.get_adapter(f"{openreview.API_URL}/notes").max_retries
    assert retry.total == 2 and retry.respect_retry_after_header
    assert retry.status_forcelist == {429, 500, 502, 503, 504}
    assert retry.allowed_methods == {"GET"}
    assert attempts == ["/profiles", *(["/notes"] * len(statuses))]
    assert source_clock.waits == waits


def test_openreview_sdk_skips_a_long_retry_after(monkeypatch, source_clock):
    monkeypatch.setattr(openreview, "cached_token", lambda: "offline-token")
    attempts = []

    def make_request(*args, **kwargs):
        attempts.append(True)
        return HTTPResponse(status=429, body=BytesIO(), headers={"Retry-After": "301"})

    monkeypatch.setattr(HTTPSConnectionPool, "_make_request", make_request)
    with pytest.raises(SourceError, match="retry later") as error:
        list(openreview.OpenReviewAdapter("ICLR", 2026).fetch())
    assert error.value.status == 429
    assert attempts == [True]
    assert source_clock.waits == []
