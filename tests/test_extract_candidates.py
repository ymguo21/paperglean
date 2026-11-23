import json
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import httpx
import pytest
import respx

from fixtures.extract.make_pdf import make_pdf
from paperglean.config import load_settings
from paperglean.extract.sections import extract_paper
from paperglean.models import Bucket, Candidate, ExtractionMethod, Path, Queue, SourceRecord, Status
from paperglean.papers import rate as arxiv_rate
from paperglean.papers.arxiv import API_URL, ArxivAdapter
from paperglean.papers.fulltext import http_client
from paperglean.store.db import Database


def extract_candidates(db, settings, candidates):
    with http_client(settings) as client:
        results = {
            candidate.paper_id: extract_paper(db, client, settings, candidate.paper_id)
            for candidate in candidates
        }
    return {paper_id: result for paper_id, result in results.items() if result is not None}


HTML = b"""
<article><h2>1. Introduction</h2><p>HTML introduction.</p>
<h2>2. Conclusions</h2><p>HTML conclusion.</p></article>
"""
ATOM = b"""
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry><id>https://arxiv.org/abs/2412.01234v1</id><title>Near Match: Extra</title></entry>
  <entry><id>http://arxiv.org/abs/2412.01235v2</id><title>Near --- Match</title></entry>
</feed>
"""


def make_candidate(db, title, slot, *, identifier=None, pdf_url=None):
    bucket = Bucket.ARXIV if identifier else Bucket.JOURNAL
    source = SourceRecord(
        source="arxiv" if identifier else "journal",
        source_id=identifier or str(slot),
        title=title,
        abstract="Metadata abstract.",
        authors=(),
        paper_date=date(2024, 12, 1),
        bucket=bucket,
        url=f"https://arxiv.org/abs/{identifier}" if identifier else f"https://example.test/{slot}",
        arxiv_id=identifier,
        pdf_url=pdf_url,
    )
    paper_id = db.upsert_paper(source)
    db.set_status(paper_id, Status.EMBEDDED)
    return Candidate(
        paper_id=paper_id, run_date=date(2024, 12, 1), path=Path.INTEREST,
        queue=Queue.INTEREST_ARXIV if identifier else Queue.INTEREST_JOURNAL,
        queue_pos=slot, gate_score=0.8, topic_scores={}, gate_model_version="test",
    )


S2_ARXIV = "https://api.semanticscholar.org/graph/v1/paper/ARXIV:"
S2_MATCH = "https://api.semanticscholar.org/graph/v1/paper/search/match"


@pytest.fixture
def mock_arxiv(monkeypatch):
    monkeypatch.setattr(arxiv_rate, "_wait", lambda *_args, **_kwargs: None)
    with respx.mock(assert_all_mocked=True) as router:
        yield router


def test_exact_title_lookup_and_cached_arxiv_source(mock_arxiv):
    lookup = mock_arxiv.get("https://export.arxiv.org/api/query").respond(200, content=ATOM)
    direct = mock_arxiv.get("https://arxiv.org/html/2412.00001").respond(200, content=HTML)
    by_title = mock_arxiv.get("https://arxiv.org/html/2412.01235v2").respond(200, content=HTML)
    settings = load_settings()
    with Database(":memory:") as db:
        first = make_candidate(db, "Known preprint", 1)
        db.upsert_paper(SourceRecord(
            source="arxiv", source_id="2412.00001", title="Known preprint",
            abstract="", authors=(), paper_date=date(2024, 12, 1),
            bucket=Bucket.ARXIV, url="https://arxiv.org/abs/2412.00001",
        ))
        second = make_candidate(db, "Near match!", 2)
        candidates = [first, second, first]
        result = extract_candidates(db, settings, candidates)
        assert extract_candidates(db, settings, candidates) == result
        assert all(db.get_paper(item.paper_id).status == Status.EMBEDDED for item in candidates)
        stored = db.conn.execute("SELECT * FROM extractions ORDER BY paper_id").fetchall()

    assert direct.call_count == by_title.call_count == lookup.call_count == 1
    assert lookup.calls.last.request.url.params["search_query"] == 'ti:"Near match!"'
    assert result[first.paper_id].method == ExtractionMethod.HTML
    assert result[second.paper_id].method == ExtractionMethod.HTML_BY_TITLE
    assert json.loads(stored[1]["outline_json"]) == ["1. Introduction", "2. Conclusions"]
    assert stored[1]["conclusion"]


def test_html_then_pdf_chain_per_candidate_and_permanent_failure_cache(mock_arxiv):
    mock_arxiv.get("https://arxiv.org/html/2412.00001").respond(404)
    mock_arxiv.get("https://arxiv.org/pdf/2412.00001").respond(200, content=make_pdf())
    mock_arxiv.get("https://arxiv.org/html/2412.00002").respond(
        200, content=b"<article><h2>Results</h2><p>Text.</p></article>"
    )
    mock_arxiv.get("https://arxiv.org/pdf/2412.00002").respond(404)
    mock_arxiv.get("https://example.test/2.pdf").respond(200, content=b"%PDF-invalid")
    mock_arxiv.get(f"{S2_ARXIV}2412.00002").respond(404)
    mock_arxiv.get("https://arxiv.org/html/2412.00003").respond(200, content=HTML)
    settings = load_settings()
    with Database(":memory:") as db:
        first = make_candidate(db, "A Synthetic Paper", 1, identifier="2412.00001")
        second = make_candidate(
            db, "Second paper", 2, identifier="2412.00002", pdf_url="https://example.test/2.pdf"
        )
        third = make_candidate(db, "Third paper", 3, identifier="2412.00003")
        candidates = [first, second, third]
        result = extract_candidates(db, settings, candidates)
        assert extract_candidates(db, settings, candidates) == result
        failed = db.get_paper(second.paper_id)
        row = db.conn.execute(
            "SELECT error, method, intro FROM extractions WHERE paper_id = ?", (second.paper_id,)
        ).fetchone()

    assert [str(call.request.url).partition("?")[0] for call in mock_arxiv.calls] == [
        "https://arxiv.org/html/2412.00001", "https://arxiv.org/pdf/2412.00001",
        "https://arxiv.org/html/2412.00002", "https://arxiv.org/pdf/2412.00002",
        "https://example.test/2.pdf", f"{S2_ARXIV}2412.00002",
        "https://arxiv.org/html/2412.00003",
    ]
    assert set(result) == {first.paper_id, third.paper_id}
    assert result[first.paper_id].intro == "This opening explains why we measure the signal."
    assert result[first.paper_id].method == ExtractionMethod.PDF
    assert result[third.paper_id].method == ExtractionMethod.HTML
    assert failed.status == Status.EXTRACT_FAILED
    assert failed.status_detail == row["error"]
    assert [part.partition(":")[0] for part in row["error"].split("; ")] == [
        "arxiv_html", "arxiv_pdf", "venue_pdf", "openreview_pdf", "pmc_pdf", "s2_pdf",
    ]
    assert "arxiv_html: No introduction text" in row["error"]
    assert "arxiv_pdf: HTTP 404" in row["error"]
    assert row["method"] is None
    assert row["intro"] is None


def test_journal_paper_falls_back_to_semantic_scholar_pdf(mock_arxiv):
    mock_arxiv.get(API_URL).respond(200, content=b'<feed xmlns="http://www.w3.org/2005/Atom"/>')
    mock_arxiv.get("https://example.test/1.pdf").respond(403)
    match = mock_arxiv.get(S2_MATCH).respond(200, json={"data": [{
        "paperId": "abc", "title": "Paywalled paper", "openAccessPdf": {"url": "https://mirror.test/1.pdf"},
    }]})
    mirror = mock_arxiv.get("https://mirror.test/1.pdf").respond(200, content=make_pdf())
    with Database(":memory:") as db:
        candidate = make_candidate(db, "Paywalled paper", 1, pdf_url="https://example.test/1.pdf")
        result = extract_candidates(db, load_settings(), [candidate])

    assert match.call_count == mirror.call_count == 1
    assert result[candidate.paper_id].method == ExtractionMethod.PDF
    assert result[candidate.paper_id].intro == "This opening explains why we measure the signal."


@pytest.mark.parametrize("error", [
    httpx.Response(429), httpx.Response(503), httpx.ReadTimeout("timeout"), httpx.ConnectError("offline"),
])
def test_retryable_pdf_errors_leave_paper_eligible(mock_arxiv, error):
    mock_arxiv.get("https://arxiv.org/html/2412.00001").respond(404)
    pdf = mock_arxiv.get("https://arxiv.org/pdf/2412.00001")
    pdf.side_effect = [error, httpx.Response(200, content=make_pdf())]
    mock_arxiv.get(f"{S2_ARXIV}2412.00001").respond(404)
    with Database(":memory:") as db:
        candidate = make_candidate(db, "A Synthetic Paper", 1, identifier="2412.00001")
        settings = load_settings()
        assert extract_candidates(db, settings, [candidate]) == {}
        assert db.get_paper(candidate.paper_id).status == Status.EMBEDDED
        assert not db.conn.execute("SELECT 1 FROM extractions").fetchone()
        assert extract_candidates(db, settings, [candidate])[candidate.paper_id].method == ExtractionMethod.PDF
    assert pdf.call_count == 2


def test_pdf_http_client_error_is_cached(mock_arxiv):
    mock_arxiv.get("https://arxiv.org/html/2412.00001").respond(404)
    pdf = mock_arxiv.get("https://arxiv.org/pdf/2412.00001").respond(403)
    mock_arxiv.get(f"{S2_ARXIV}2412.00001").respond(404)
    with Database(":memory:") as db:
        candidate = make_candidate(db, "Restricted paper", 1, identifier="2412.00001")
        settings = load_settings()
        assert extract_candidates(db, settings, [candidate]) == {}
        assert extract_candidates(db, settings, [candidate]) == {}
        assert db.get_paper(candidate.paper_id).status == Status.EXTRACT_FAILED
        assert "arxiv_pdf: HTTP 403" in db.conn.execute("SELECT error FROM extractions").fetchone()[0]
    assert pdf.call_count == 1


def test_title_without_exact_match_and_no_pdf_fails(mock_arxiv):
    mock_arxiv.get(API_URL).respond(200, content=ATOM)
    mock_arxiv.get(S2_MATCH).respond(404)
    with Database(":memory:") as db:
        candidate = make_candidate(db, "Different match", 1)
        result = extract_candidates(db, load_settings(), [candidate])
        failed = db.get_paper(candidate.paper_id)

    assert result == {}
    assert failed.status == Status.EXTRACT_FAILED
    assert failed.status_detail == (
        "arxiv_html: no exact arXiv title match; arxiv_pdf: no arXiv ID found; "
        "venue_pdf: no venue PDF URL; openreview_pdf: no OpenReview ID; pmc_pdf: no PMCID found; "
        "s2_pdf: no openAccessPdf URL"
    )


@pytest.mark.parametrize(("interval", "expected"), [(1, 3), (5, 5)])
def test_arxiv_api_and_extraction_share_a_rate_limiter(monkeypatch, interval, expected):
    elapsed = 37.0
    delays = []
    requests = []

    def sleep(duration):
        nonlocal elapsed
        delays.append(duration)
        elapsed += duration

    def reply(status, **kwargs):
        def respond(request):
            requests.append((request.url.host, elapsed))
            return httpx.Response(status, **kwargs)
        return respond

    monkeypatch.setattr(arxiv_rate, "time", SimpleNamespace(time=lambda: elapsed, sleep=sleep))
    settings = load_settings()
    settings = replace(settings, arxiv={**settings.arxiv, "request_interval_seconds": interval})
    publisher_pdf = "https://example.test/1.pdf"
    arxiv_pdf = "https://www.arxiv.org/pdf/2412.00001"
    with respx.mock as router, Database(":memory:") as db:
        router.get(url__startswith=API_URL).mock(
            side_effect=reply(200, content=b'<feed xmlns="http://www.w3.org/2005/Atom"/>'),
        )
        router.get("https://arxiv.org/html/2412.00001").mock(side_effect=reply(404))
        router.get("https://arxiv.org/pdf/2412.00001").mock(side_effect=reply(404))
        router.get(publisher_pdf).mock(side_effect=reply(302, headers={"Location": arxiv_pdf}))
        router.get(arxiv_pdf).mock(side_effect=reply(200, content=make_pdf()))

        assert list(ArxivAdapter(request_interval_seconds=interval).fetch(limit=1)) == []
        candidate = make_candidate(
            db, "A Synthetic Paper", 1, identifier="2412.00001", pdf_url=publisher_pdf,
        )
        assert extract_candidates(db, settings, [candidate])[candidate.paper_id].method == ExtractionMethod.PDF

    assert delays == [expected] * 3
    assert requests == [
        ("export.arxiv.org", 37),
        ("arxiv.org", 37 + expected),
        ("arxiv.org", 37 + 2 * expected),
        ("example.test", 37 + 2 * expected),
        ("www.arxiv.org", 37 + 3 * expected),
    ]


@pytest.mark.live
def test_live_arxiv_html():
    identifiers = ("2501.12948", "2412.19437", "2407.21783", "2411.15771", "2404.02965")
    with Database(":memory:") as db:
        candidates = [
            make_candidate(db, f"Smoke test {identifier}", index, identifier=identifier)
            for index, identifier in enumerate(identifiers, start=1)
        ]
        results = extract_candidates(db, load_settings(), candidates)
        for identifier, candidate in zip(identifiers, candidates, strict=True):
            result = results.get(candidate.paper_id)
            assert result is not None, db.get_paper(candidate.paper_id).status_detail
            assert result.method == ExtractionMethod.HTML
            print(identifier, len(result.outline), len(result.intro), len(result.conclusion or ""))
