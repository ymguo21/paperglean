import json
from datetime import date, timedelta
from functools import partial
from pathlib import Path

import httpx
import pytest
import requests
import respx

from paperglean.models import Bucket, DecisionType, SourceRecord
from paperglean.papers import arxiv
from paperglean.papers.resolve import resolve
from paperglean.sources import jmlr, natmi, openreview, pmlr
from paperglean.sources.registry import apply_decision_overrides

resolve_seed = partial(resolve, seed=True)

FIXTURES = Path(__file__).parent / "fixtures" / "sources"


def COLT(year):
    return pmlr.PmlrAdapter("COLT", "COLT|Conference on Learning Theory", year, source="colt")


@pytest.fixture
def arxiv_feed(source_clock):
    feed = (FIXTURES / "arxiv.xml").read_text()

    def reply(request):
        params = request.url.params
        if params.get("start") not in (None, "0"):
            return httpx.Response(200, text='<feed xmlns="http://www.w3.org/2005/Atom"/>')
        return httpx.Response(200, text=feed)

    with respx.mock:
        route = respx.get(url__startswith=arxiv.API_URL).mock(side_effect=reply)
        yield route, source_clock.waits


def test_arxiv_collects_cross_lists_and_uses_first_submission_date(arxiv_feed):
    route, waits = arxiv_feed
    records = list(arxiv.ArxivAdapter(until=date(2017, 6, 19)).fetch(since=date(2017, 6, 12)))

    assert [record.source_id for record in records] == ["1706.03762", "1706.03999"]
    assert records[0].paper_date == date(2017, 6, 12)
    assert records[0].pdf_url == "https://arxiv.org/pdf/1706.03762"
    assert records[0].raw["primary_category"] == "cs.CL"
    assert route.calls[0].request.url.params["search_query"] == (
        "(cat:cs.LG OR cat:cs.AI OR cat:stat.ML) AND submittedDate:[201706120000 TO 201706192359]"
    )

    adapter = arxiv.ArxivAdapter(include_cross_list=False, until=date(2017, 6, 19))
    records = list(adapter.fetch(since=date(2017, 6, 12)))
    assert [record.source_id for record in records] == ["1706.03999"]
    assert waits == [5]


def _no_title_matches():
    respx.get(url__startswith="https://api2.openreview.net/notes/search").respond(200, json={"notes": []})
    respx.get(url__startswith="https://api.openalex.org/works").respond(200, json={"results": []})
    return respx.get(url__startswith="https://api.semanticscholar.org/graph/v1/paper/search/match").respond(
        404, json={"error": "Title match not found"},
    )


def test_seed_lookup_requires_exact_normalized_title_or_id(arxiv_feed):
    route, waits = arxiv_feed
    _no_title_matches()

    assert resolve_seed("arxiv:1706.03762v7").arxiv_id == "1706.03762"
    assert resolve_seed("title:  Ａttention is all you need!").arxiv_id == "1706.03762"
    assert resolve_seed("title: Attention Is All You") is None
    assert resolve_seed("arxiv:unknown") is None
    assert resolve_seed("arxiv:1706.03333") is None
    assert resolve_seed("pmid:39609566") is None
    assert route.calls[0].request.url.params["id_list"] == "1706.03762v7"
    assert waits == [5, 5, 5]


@respx.mock
def test_seed_doi_resolves_through_semantic_scholar_then_openalex(source_clock):
    s2 = respx.get(url__startswith="https://api.semanticscholar.org/graph/v1/paper/DOI:10.1038").respond(200, json={
        "paperId": "s2id", "title": "Nucleotide Transformer", "abstract": "An abstract.", "authors": [],
        "year": 2024, "publicationDate": "2024-11-28", "externalIds": {"DOI": "10.1038/s41592-024-02523-z"},
        "venue": "Nature Methods",
    })
    respx.get(url__startswith="https://api.semanticscholar.org/graph/v1/paper/DOI:10.1234").respond(404)
    respx.get(url__startswith="https://api.openalex.org/works").respond(500)
    assert resolve_seed("doi:10.1038/s41592-024-02523-z").doi == "10.1038/s41592-024-02523-z"
    assert s2.called
    assert resolve_seed("doi:10.1234/missing") is None  # a failed fallback leaves the seed unresolved


def test_seed_title_tries_arxiv_before_other_sources(arxiv_feed):
    others = respx.route(url__regex=r"https://(api2\.openreview|api\.semanticscholar|api\.openalex)")

    assert resolve_seed("title: Attention is all you need").source == "arxiv"
    assert not others.called


def test_seed_title_falls_back_to_openreview(arxiv_feed):
    respx.get(url__startswith="https://api2.openreview.net/notes/search").respond(200, json={"notes": [
        {"id": "other", "content": {"title": {"value": "Prior forgetting"}, "abstract": {"value": "x"}}},
        {"id": "p37", "cdate": 1747038179405, "pdate": 1758217571609, "content": {
            "title": {"value": "Prior Forgetting and In-Context Overfitting"},
            "abstract": {"value": "An abstract."}, "authors": {"value": ["A. Author"]},
            "venue": {"value": "NeurIPS 2025 poster"}, "venueid": {"value": "NeurIPS.cc/2025/Conference"},
            "pdf": {"value": "/pdf/abc.pdf"},
        }},
    ]})
    later = respx.route(url__regex=r"https://(api\.semanticscholar|api\.openalex)")

    record = resolve_seed("title: Prior forgetting and in-context overfitting")

    assert record.source == "openreview"
    assert record.openreview_id == "p37"
    assert (record.venue, record.venue_year, record.decision_raw) == ("NeurIPS", 2025, "NeurIPS 2025 poster")
    assert record.paper_date == date(2025, 9, 18)
    assert record.pdf_url == "https://openreview.net/pdf/abc.pdf"
    assert record.abstract == "An abstract."
    assert not later.called


def test_seed_title_falls_back_to_semantic_scholar_with_key(arxiv_feed, source_clock):
    arxiv_feed[0].side_effect = httpx.ConnectError("Unavailable")
    respx.get(url__startswith="https://api2.openreview.net/notes/search").respond(500)
    openalex = respx.get(url__startswith="https://api.openalex.org/works")
    route = respx.get(url__startswith="https://api.semanticscholar.org/graph/v1/paper/search/match")
    route.side_effect = [httpx.Response(429), httpx.Response(
        200, json={"data": [{
            "paperId": "s2id", "title": "Sample paper.", "abstract": "A test abstract.",
            "authors": [{"name": "A. Author"}], "year": 2024, "publicationDate": None,
            "externalIds": {"DOI": "10.1/x"}, "venue": "Some Journal",
        }]},
    )]
    record = resolve_seed("title: Sample paper", s2_api_key="secret")

    assert route.call_count == 2 and source_clock.waits == [5, 5, 5]
    assert route.calls[0].request.headers["x-api-key"] == "secret"
    assert route.calls[0].request.url.params["query"] == "Sample paper"
    assert record.source == "semantic_scholar"
    assert record.paper_date == date(2024, 1, 1)
    assert record.url == "https://doi.org/10.1/x"
    assert record.abstract == "A test abstract."
    assert not openalex.called


def test_seed_title_skips_semantic_scholar_match_without_abstract(arxiv_feed):
    respx.get(url__startswith="https://api2.openreview.net/notes/search").respond(200, json={"notes": []})
    respx.get(url__startswith="https://api.openalex.org/works").respond(200, json={"results": []})
    route = respx.get(url__startswith="https://api.semanticscholar.org/graph/v1/paper/search/match").respond(
        200, json={"data": [{"paperId": "s2id", "title": "Sample paper", "abstract": None, "year": 2024}]},
    )

    assert resolve_seed("title: Sample paper") is None
    assert "x-api-key" not in route.calls[0].request.headers


def test_seed_title_falls_back_to_openalex_last(arxiv_feed):
    _no_title_matches()
    work = {
        "id": "https://openalex.org/W77", "doi": "https://doi.org/10.1/oa", "title": "Sample paper.",
        "publication_date": "2023-05-06", "publication_year": 2023, "abstract_inverted_index": {"An": [0], "abstract.": [1]},
        "authorships": [{"author": {"display_name": "A. Author"}}], "primary_location": {"source": {"display_name": "J"}},
    }
    route = respx.get(url__startswith="https://api.openalex.org/works").respond(200, json={"results": [
        {**work, "id": "https://openalex.org/W1", "title": "Sample paper", "abstract_inverted_index": None}, work,
    ]})

    record = resolve_seed("title: Sample paper", openalex_api_key="oa-key")

    assert (record.source, record.openalex_id, record.doi, record.abstract) == ("openalex", "W77", "10.1/oa", "An abstract.")
    assert record.paper_date == date(2023, 5, 6)
    params = route.calls.last.request.url.params
    assert (params["search"], params["api_key"]) == ("Sample paper", "oa-key") and "mailto" not in params


@respx.mock
def test_jmlr_combines_current_feed_and_historical_volumes():
    for url, fixture in (
        (jmlr.RSS_URL, "jmlr.xml"),
        (jmlr.VOLUMES_URL, "jmlr-index.html"),
        (f"{jmlr.VOLUMES_URL}v26", "jmlr-volume.html"),
        (f"{jmlr.VOLUMES_URL}v26/24-1111.html", "jmlr-paper.html"),
    ):
        respx.get(url).respond(text=(FIXTURES / fixture).read_text())
    records = list(jmlr.JmlrAdapter().fetch(since=date(2025, 6, 1)))
    assert [record.source_id for record in records] == ["25-1670", "24-1111"]
    assert records[0].paper_date == date(2026, 1, 1)
    assert records[1].paper_date == date(2025, 1, 1)
    assert records[1].authors == ("Example First Author", "Example Second Author")
    assert records[1].pdf_url.startswith("https://jmlr.org/")
    assert "adaptive design" in records[1].abstract


@respx.mock
def test_natmi_filters_its_listing_and_reads_article_metadata():
    respx.get(url__startswith=natmi.ARTICLES_URL).mock(side_effect=[
        httpx.Response(200, text=(FIXTURES / "natmi-listing.html").read_text()),
        httpx.Response(200, text='<article><span data-test="article.type">Article</span>'
                       '<time datetime="2024-03-06"></time><a class="c-card__link" href="/old">Old</a></article>'),
    ])
    respx.get(f"{natmi.BASE_URL}/articles/s42256-026-01327-4").respond(
        text=(FIXTURES / "natmi-article.html").read_text()
    )

    records = list(natmi.NatmiAdapter().fetch(since=date(2026, 11, 15)))
    assert len(records) == 1
    record = records[0]
    assert record.article_type == "Article"
    assert record.paper_date == date(2026, 11, 16)
    assert record.authors == ("Chenhao Wang",)
    assert record.doi == "10.1038/s42256-026-01327-4"
    assert record.pdf_url.endswith("s42256-026-01327-4.pdf")


@respx.mock
def test_colt_uses_volume_date_and_skips_preface():
    respx.get(pmlr.CATALOG_URL).respond(text=(FIXTURES / "pmlr-index.html").read_text())
    respx.get(f"{pmlr.CATALOG_URL}v291/assets/bib/citeproc.yaml").respond(
        text=(FIXTURES / "pmlr-citeproc.yaml").read_text()
    )
    records = list(COLT(2025).fetch())

    assert len(records) == 1
    record = records[0]
    assert record.source_id == "agrawal25a"
    assert record.decision_type == DecisionType.UNTIERED
    assert record.venue_year == 2025
    assert record.paper_date == date(2025, 7, 2)
    assert record.authors == ("Priyank Agrawal", "Shipra Agrawal")


def test_openreview_reads_accepted_tiers_and_discards_raw_review_replies(monkeypatch):
    body = (FIXTURES / "openreview-iclr.json").read_text()
    notes = json.loads(body)["notes"]
    calls = []

    def get(session, url, **kwargs):
        assert url == f"{openreview.API_URL}/notes"
        assert kwargs["headers"]["Authorization"] == "Bearer offline-example"
        params = kwargs["params"]
        assert params["content.venueid"] == "ICLR.cc/2026/Conference"
        assert params["details"] == "replies"
        calls.append(params["offset"])
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({"notes": notes[params["offset"]:][:params["limit"]]}).encode()
        return response

    monkeypatch.setattr(requests.Session, "get", get)
    monkeypatch.setattr(openreview, "cached_token", lambda: "offline-example")
    adapter = openreview.OpenReviewAdapter("ICLR", 2026)
    records = list(adapter.fetch(limit=4))
    assert calls == [0, 4]
    assert [record.decision_type for record in records] == [
        DecisionType.ORAL, DecisionType.SPOTLIGHT, DecisionType.POSTER,
    ]
    assert records[0].decision_raw == "ICLR 2026 Oral"
    assert records[0].rating_mean == 7
    assert records[0].paper_date == date(2026, 1, 26)
    assert records[1].paper_date == date(2026, 1, 1)
    assert records[0].raw == {}
    assert records[2].rating_mean is None
    assert next(adapter.fetch(limit=1)).rating_mean == 7


def test_openreview_decision_override_precedence(monkeypatch):
    def tier(label, overrides):
        record = SourceRecord(
            title="T", abstract="A", authors=(), paper_date=date(2025, 1, 1), bucket=Bucket.CONFERENCE,
            url="https://example.test", source="openreview", source_id="x", decision_raw=label,
            decision_type=openreview.decision_type(label),
        )
        return next(apply_decision_overrides(iter([record]), overrides)).decision_type

    overrides = {"Featured": DecisionType.ORAL, "*": DecisionType.SPOTLIGHT}
    assert tier("Featured", overrides) == DecisionType.ORAL
    assert tier("NeurIPS 2025 Oral", overrides) == DecisionType.SPOTLIGHT
    assert tier("NeurIPS 2025 ORAL", {}) == DecisionType.ORAL
    assert tier("neurips 2025 SPOTLight", {}) == DecisionType.SPOTLIGHT
    assert tier("Any accepted label", {}) == DecisionType.POSTER


def test_openreview_rating_parses_fallback_fields():
    replies = [
        {"content": {"recommendation": {"value": "6: marginally above"}}},
        {"content": {"rating": "unavailable", "overall_rating": 8}},
        {"content": {"overall_assessment": " 4.5 – borderline"}},
        {"content": {"score": {"value": 9.5}}},
        {"content": {"rating": True}},
        {"content": {"rating": "inf", "score": float("inf")}},
        {"invitation": "ICLR/Decision", "content": {"rating": 90}},
        {"content": []},
    ]
    assert openreview._rating_mean(replies) == 7
    assert openreview._rating_mean(replies[4:]) is None


@pytest.mark.live
def test_live_arxiv():
    today = date.today()
    records = list(arxiv.ArxivAdapter(until=today).fetch(since=today - timedelta(days=7), limit=2))
    assert 0 < len(records) <= 2
    assert all(record.abstract and record.arxiv_id for record in records)


@pytest.mark.live
def test_live_jmlr():
    records = list(jmlr.JmlrAdapter().fetch(limit=2))
    assert 0 < len(records) <= 2
    assert all(record.abstract and record.pdf_url for record in records)


@pytest.mark.live
def test_live_natmi():
    records = list(natmi.NatmiAdapter().fetch(limit=2))
    assert 0 < len(records) <= 2
    assert all(record.article_type == "Article" and record.doi for record in records)


@pytest.mark.live
def test_live_colt():
    records = list(COLT(2025).fetch(limit=2))
    assert 0 < len(records) <= 2
    assert all(record.decision_type == DecisionType.UNTIERED for record in records)


@pytest.mark.live
def test_live_openreview():
    records = list(openreview.OpenReviewAdapter("ICLR", 2026).fetch(limit=2))
    assert 0 < len(records) <= 2
    assert all(record.openreview_id and record.decision_type for record in records)
