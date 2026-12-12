import json
import shutil
from pathlib import Path
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
import respx

from fixtures.extract.make_pdf import make_pdf
from paperglean import check, daily
from paperglean.cli import main
from paperglean.config import load_settings
from paperglean.models import Bucket, SourceRecord
from paperglean.papers import arxiv, openalex, openreview, rate, resolve, s2
from paperglean.papers.fulltext import documents, http_client, is_transient
from paperglean.papers.html import html_markdown
from paperglean.papers.refs import Ref, parse_ref
from paperglean.paths import REPO_ROOT, user_paths
from paperglean.papers.openreview_auth import LOGIN_COMMAND, OpenReviewAuthError
from paperglean.store.db import Database

ATOM = Path(__file__).with_name("fixtures").joinpath("sources/arxiv.xml").read_bytes()
EMPTY_ATOM = b'<feed xmlns="http://www.w3.org/2005/Atom"/>'
OPENALEX_WORKS = json.loads(Path(__file__).with_name("fixtures").joinpath("sources/openalex-works.json").read_text())
OPENREVIEW_NOTE = {
    "id": "forum01", "forum": "forum01", "pdate": 1715000000000,
    "content": {
        "title": {"value": "OpenReview paper"}, "abstract": {"value": "An OpenReview abstract."},
        "authors": {"value": ["Example Author"]}, "venueid": {"value": "ICLR.cc/2024/Conference"},
        "venue": {"value": "ICLR 2024 Poster"}, "pdf": {"value": "/pdf?id=forum01"},
    },
}


@pytest.fixture
def remote():
    with respx.mock(assert_all_called=False) as router:
        yield router


def get(router, url, **params):
    return router.get(url__startswith=url, params=params) if params else router.get(url__startswith=url)


def paper(identifier, year=2024, count=10):
    return {
        "paperId": identifier, "title": f"Test paper {identifier}", "year": year,
        "citationCount": count, "abstract": "A full abstract. " * 250,
        "publicationDate": f"{year}-04-03",
    }


@pytest.mark.parametrize(("raw", "kind", "value"), [
    ("arxiv:2212.07677v2", "arxiv", "2212.07677v2"),
    ("https://arxiv.org/pdf/hep-th/9901001v1.pdf", "arxiv", "hep-th/9901001v1"),
    ("https://arxiv.org/html/2212.07677v1", "arxiv", "2212.07677v1"),
    ("https://dx.doi.org/10.1234/item", "doi", "10.1234/item"),
    ("doi:10.1234/a/b", "doi", "10.1234/a/b"),
    ("https://openreview.net/forum?id=Ab0_c", "openreview", "Ab0_c"),
    ("openreview:Ab0_c", "openreview", "Ab0_c"),
    ("https://openalex.org/W2741809807", "openalex", "W2741809807"),
    ("https://api.openalex.org/works/W2741809807", "openalex", "W2741809807"),
    ("openalex:w2741809807", "openalex", "W2741809807"),
    ("https://www.semanticscholar.org/paper/a-title/abc123?foo=bar", "s2", "abc123"),
    ("s2:abc123", "s2", "abc123"),
    ('title:"Exact title"', "title", "Exact title"),
    ("title: Exact title", "title", "Exact title"),
    ("2024-03-04/2", "card", "2024-03-04/2"),
    ("pmid:39609566", "pmid", "39609566"),
    ("https://pubmed.ncbi.nlm.nih.gov/39609566/", "pmid", "39609566"),
    ("pmcid:pmc11810778", "pmcid", "PMC11810778"),
    ("pmcid:11810778", "pmcid", "PMC11810778"),
    ("https://pmc.ncbi.nlm.nih.gov/articles/PMC11810778/", "pmcid", "PMC11810778"),
    ("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11810778/", "pmcid", "PMC11810778"),
    ("https://www.biorxiv.org/content/10.1101/2024.12.16.628673v2.full", "doi", "10.1101/2024.12.16.628673"),
    ("https://www.biorxiv.org/content/10.1101/2024.12.16.628673v1", "doi", "10.1101/2024.12.16.628673"),
])
def test_single_ref_parser(raw, kind, value):
    assert parse_ref(raw) == Ref(kind, value)


@pytest.mark.parametrize("ref", [
    "2212.07677", "https://example.org", "2024-02-30/1", "pmid:12a", "pmcid:PMCX1",
    "openalex:A123", "title:",
])
def test_unknown_refs_list_the_accepted_forms(ref):
    with pytest.raises(ValueError, match=r"Accepted forms: arxiv:.*title:.*YYYY-MM-DD/N"):
        parse_ref(ref)


def test_arxiv_search_translates_keywords_and_enriches_once(remote, capsys):
    atom = get(remote, arxiv.API_URL).respond(content=ATOM)
    enrich = remote.post(f"{s2.GRAPH}/paper/batch").respond(json=[
        {"paperId": "known", "citationCount": 21}, {"paperId": "other", "citationCount": 100},
    ])
    assert main(["paper", "search", "arxiv", 'attention:" all! [need]', "--since", "2017",
                 "--sort", "citations", "--limit", "1", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    query = atom.calls.last.request.url.params
    assert query["search_query"] == (
        "all:attention AND all:all AND all:need AND submittedDate:"
        f"[201701010000 TO {datetime.now(UTC):%Y%m%d}2359]"
    )
    assert query["max_results"] == "100" and query["sortBy"] == "relevance"
    assert enrich.call_count == 1
    assert json.loads(enrich.calls.last.request.content) == {"ids": ["ARXIV:1706.03762", "ARXIV:1706.03999"]}
    assert data["results"][0]["ids"]["s2"] == "other"
    assert data["results"][0]["citation_count"] == 100


def test_openreview_search_keeps_keywords_and_filters_locally(remote, capsys):
    route = get(remote, f"{openreview.API_URL}/notes/search").respond(json={
        "notes": [OPENREVIEW_NOTE, {**OPENREVIEW_NOTE, "id": "old", "forum": "old", "pdate": 1600000000000,
                                   "content": {"title": {"value": "Old"}}}],
    })
    assert main(["paper", "search", "openreview", "signal (test)", "--since", "2024", "--json"]) == 0
    assert [item["ids"]["openreview"] for item in json.loads(capsys.readouterr().out)["results"]] == ["forum01"]
    assert dict(route.calls.last.request.url.params) == {"term": "signal (test)", "source": "forum", "limit": "100"}


def test_s2_search_pool_date_sort_and_complete_abstract(remote, capsys):
    route = get(remote, f"{s2.GRAPH}/paper/search").respond(json={
        "data": [paper("old", 2023, 1000), paper("first", 2024, 7), paper("second", 2025, 2)],
    })
    assert main(["paper", "search", "s2", "signal (test)", "--since", "2024", "--sort", "date", "--limit", "1"]) == 0
    output = capsys.readouterr().out
    assert "1. Test paper second" in output and "first" not in output and "1,000" not in output
    assert output.count("A full abstract.") == 250
    params = route.calls.last.request.url.params
    assert (params["query"], params["year"], params["limit"]) == ("signal (test)", "2024-", "100")


def test_openalex_search_rebuilds_abstracts_and_fills_ids(remote, capsys, monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "offline-example")
    route = get(remote, openalex.WORKS).respond(json=OPENALEX_WORKS)
    batch = remote.post(f"{s2.GRAPH}/paper/batch").respond(json=[None, None, None, {"paperId": "p", "citationCount": 3}])
    assert main(["paper", "search", "openalex", "open access", "--since", "2018", "--json"]) == 0
    first, preprint, undated = json.loads(capsys.readouterr().out)["results"]
    assert first["abstract"] == "Despite growing interest in Open Access (OA), little Open Access"
    assert first["ids"] == {"arxiv": None, "doi": "10.7717/peerj.4375", "openreview": None, "s2": None,
                            "openalex": "W2741809807", "pmid": None, "pmcid": None}
    assert (first["date"], first["venue"], first["authors"], first["url"], first["pdf_url"]) == (
        "2018-02-13", "PeerJ", ["Heather Piwowar", "Stefanie Haustein"], "https://doi.org/10.7717/peerj.4375",
        "https://peerj.com/articles/4375.pdf")
    assert (preprint["ids"]["arxiv"], preprint["ids"]["doi"], preprint["abstract"]) == (
        "2401.00001", "10.48550/arxiv.2401.00001", "")
    assert (undated["ids"]["arxiv"], undated["ids"]["doi"], undated["year"], undated["date"], undated["url"]) == (
        "2305.00002", None, 2023, None, "https://openalex.org/W4300000002")
    assert undated["citation_count"] == 3
    params = route.calls.last.request.url.params
    assert (params["search"], params["filter"], params["per-page"], params["api_key"]) == (
        "open access", "from_publication_date:2018-01-01", "100", "offline-example")
    assert "abstract_inverted_index" in params["select"] and "mailto" not in params and "email" not in params
    assert route.calls.last.request.headers["user-agent"] == rate.USER_AGENT
    assert json.loads(batch.calls.last.request.content) == {"ids": [
        "DOI:10.7717/peerj.4375", "ARXIV:2401.00001", "DOI:10.48550/arxiv.2401.00001", "ARXIV:2305.00002",
    ]}


def test_openalex_refs_and_dois_resolve_through_openalex(remote, capsys):
    work = OPENALEX_WORKS["results"][2]
    by_id = get(remote, f"{openalex.WORKS}/W4300000002").respond(json=work)
    remote.post(f"{s2.GRAPH}/paper/batch").respond(json=[None])
    assert main(["paper", "show", "https://openalex.org/W4300000002", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert (shown["title"], shown["ids"]["openalex"], shown["ids"]["arxiv"]) == (
        "A work without a DOI", "W4300000002", "2305.00002")
    assert "abstract_inverted_index" in by_id.calls.last.request.url.params["select"]

    s2_doi = remote.get(url__regex=r"/graph/v1/paper/DOI:10\.7717").respond(404)
    by_doi = get(remote, f"{openalex.WORKS}/doi:10.7717/peerj.4375").respond(json=OPENALEX_WORKS["results"][0])
    assert main(["paper", "show", "doi:10.7717/peerj.4375", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ids"]["openalex"] == "W2741809807"
    assert s2_doi.called and by_doi.called


def test_citation_batch_failure_has_single_notice_and_retains_order(remote, capsys):
    get(remote, arxiv.API_URL).respond(content=ATOM)
    remote.post(f"{s2.GRAPH}/paper/batch").respond(503)
    assert main(["paper", "search", "arxiv", "attention", "--sort", "citations", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [item["ids"]["arxiv"] for item in data["results"]] == ["1706.03762", "1706.03999"]
    assert all(item["citation_count"] is None for item in data["results"])
    assert data["notices"] == ["Citation counts unavailable (Semantic Scholar: HTTP 503). Using relevance order."]


@pytest.mark.parametrize(("action", "field"), [("citations", "citingPaper"), ("references", "citedPaper")])
def test_relationships_sort_with_one_source_page(remote, capsys, action, field):
    route = get(remote, f"{s2.GRAPH}/paper/ARXIV:2212.07677/{action}").respond(json={
        "data": [{field: paper("first", 2024, 7)}, {field: paper("second", 2025, 20)}, {field: paper("old", 2023, 99)}],
        "next": 1000,
    })
    assert main(["paper", action, "arxiv:2212.07677", "--since", "2024", "--limit", "1", "--json"]) == 0
    assert route.call_count == 1 and route.calls.last.request.url.params["limit"] == "1000"
    assert "Test paper second" == json.loads(capsys.readouterr().out)["results"][0]["title"]


def test_similar_preserves_source_order_and_sends_both_ref_groups(remote, capsys):
    route = remote.post(f"{s2.RECOMMENDATIONS}/papers").respond(json={
        "recommendedPapers": [paper("old", 2023, 90), paper("first", 2024, 7), paper("second", 2025, 20)],
    })
    assert main(["paper", "similar", "arxiv:2212.07677", "s2:xyz", "--not", "doi:10.1234/y",
                 "--not", "doi:10.1234/x", "--since", "2024", "--limit", "1", "--json"]) == 0
    assert json.loads(route.calls.last.request.content) == {
        "positivePaperIds": ["ARXIV:2212.07677", "xyz"], "negativePaperIds": ["DOI:10.1234/y", "DOI:10.1234/x"],
    }
    assert "Test paper first" == json.loads(capsys.readouterr().out)["results"][0]["title"]


def test_s2_retries_twice_and_reports_status_without_credentials(remote, capsys, source_clock):
    route = get(remote, f"{s2.GRAPH}/paper/search").respond(429)
    assert main(["paper", "search", "s2", "signal"]) == 1
    output = capsys.readouterr()
    assert source_clock.waits == [5, 5] and route.call_count == 3
    assert len(output.err.splitlines()) == 1 and "HTTP 429" in output.err and "S2_API_KEY" in output.err
    assert output.out == ""


def test_show_and_check_use_same_resolver(remote, capsys, monkeypatch):
    assert check.resolve_seed is daily.resolve_seed is resolve.resolve
    route = get(remote, arxiv.API_URL).respond(content=ATOM)
    remote.post(f"{s2.GRAPH}/paper/batch").respond(json=[{"paperId": "example", "citationCount": 4}])
    assert main(["paper", "show", "arxiv:1706.03762", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    paths = user_paths()
    shutil.copyfile(REPO_ROOT / "tests/fixtures/profile_with_seeds.yaml", paths.profile)
    monkeypatch.setenv("LLM_API_KEY", "offline")
    monkeypatch.setenv("LLM_MODEL", "offline")
    monkeypatch.setenv("EMBED_API_KEY", "offline")
    monkeypatch.setattr(check, "_llm", lambda _: "Reachable")
    monkeypatch.setattr(check, "_embedding", lambda _: "Reachable")
    monkeypatch.setattr(check, "_openreview", lambda: "Accepted")
    monkeypatch.setattr(check, "create_embedding_client", lambda _: None)
    monkeypatch.setattr(check, "schedule_action", lambda *_args, **_kwargs: {"registered": False})
    abstracts = []

    def prepare(_db, _settings, _profile, _embedding, resolver):
        abstracts.append(resolver("arxiv:1706.03762").abstract)
        return {}

    monkeypatch.setattr(check, "prepare_seeds", prepare)
    assert main(["check"]) == 0
    assert abstracts == [result["abstract"]]
    assert result["citation_count"] == 4 and route.call_count == 2


def test_show_openreview_uses_an_extra_reply_request(remote, capsys, monkeypatch):
    monkeypatch.setattr(openreview, "cached_token", lambda **_kwargs: "offline-example")
    replies = get(remote, f"{openreview.API_URL}/notes", id="forum01", details="replies").respond(json={"notes": [{
        **OPENREVIEW_NOTE, "details": {"replies": [{"content": {"rating": {"value": "7: accept"}}}]},
    }]})
    note = get(remote, f"{openreview.API_URL}/notes", id="forum01").respond(json={"notes": [OPENREVIEW_NOTE]})
    assert main(["paper", "show", "openreview:forum01", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["decision"] == "ICLR 2024 Poster" and result["rating_mean"] == 7
    assert result["notices"] == []
    assert note.call_count == replies.call_count == 1
    assert note.calls.last.request.headers["authorization"] == "Bearer offline-example"


@pytest.mark.parametrize("json_output", [False, True])
def test_show_keeps_openreview_title_match_when_replies_fail(remote, capsys, json_output):
    get(remote, arxiv.API_URL).respond(content=EMPTY_ATOM)
    get(remote, f"{openreview.API_URL}/notes/search", term="OpenReview paper", content="title",
        source="forum", limit=10).respond(json={"notes": [OPENREVIEW_NOTE]})
    replies = get(remote, f"{openreview.API_URL}/notes", id="forum01", details="replies").respond(403)
    args = ["paper", "show", 'title:"OpenReview paper"']
    assert main(args + (["--json"] if json_output else [])) == 0
    output = capsys.readouterr()
    notice = f"OpenReview rating unavailable (OpenReview: HTTP 403. {LOGIN_COMMAND})"
    assert output.err == ""
    assert replies.call_count == 1 and "authorization" not in replies.calls.last.request.headers
    if json_output:
        record = json.loads(output.out)
        assert record["notices"] == [notice]
        assert record["rating_mean"] is None
        assert record["decision"] == "ICLR 2024 Poster"
        assert record["abstract"] == "An OpenReview abstract."
    else:
        assert output.out.splitlines()[:2] == [f"Notice: {notice}", "OpenReview paper"]
        assert "Mean rating:" not in output.out
        assert "Decision: ICLR 2024 Poster\n" in output.out
        assert output.out.endswith("An OpenReview abstract.\n")


@pytest.mark.parametrize("status", [401, 403, 503])
def test_show_openreview_lookup_reports_authentication_hint_for_anonymous_denial(remote, capsys, status):
    get(remote, f"{openreview.API_URL}/notes", id="forum01").respond(status)
    assert main(["paper", "show", "openreview:forum01"]) == 1
    output = capsys.readouterr()
    hint = f". {LOGIN_COMMAND}" if status in {401, 403} else ""
    assert output.err == f"paperglean: OpenReview: HTTP {status}{hint}\n"
    assert output.out == ""


@pytest.mark.parametrize("json_output", [False, True])
def test_show_reports_citation_enrichment_failure_and_keeps_record(remote, capsys, json_output):
    get(remote, arxiv.API_URL).respond(content=ATOM)
    remote.post(f"{s2.GRAPH}/paper/batch").respond(503)
    args = ["paper", "show", "arxiv:1706.03762"]
    assert main(args + (["--json"] if json_output else [])) == 0
    output = capsys.readouterr()
    notice = "Citation counts unavailable (Semantic Scholar: HTTP 503)"
    assert output.err == ""
    if json_output:
        record = json.loads(output.out)
        assert record["notices"] == [notice]
        assert record["citation_count"] is None
        assert record["ids"]["arxiv"] == "1706.03762"
    else:
        assert output.out.splitlines()[0] == f"Notice: {notice}"
        assert "arxiv:1706.03762\n" in output.out
        assert "Citations:" not in output.out


def test_card_uses_pool_identifiers_without_adding_any_record(remote, capsys):
    target = user_paths().db
    with Database(target) as db:
        db.conn.executescript("""
            DROP TABLE screenings;
            DROP TABLE papers;
            CREATE TABLE screenings (paper_id, run_date, card_no);
            CREATE TABLE papers (id, arxiv_id, doi, openreview_id, title, pdf_url);
            INSERT INTO papers VALUES (1, '1706.03762', '10.1234/cached', NULL, 'Example', NULL);
            INSERT INTO screenings VALUES (1, '2024-03-04', 2);
        """)
    before = target.read_bytes()
    get(remote, arxiv.API_URL).respond(content=ATOM)
    remote.post(f"{s2.GRAPH}/paper/batch").respond(json=[None, None])
    assert main(["paper", "show", "2024-03-04/2", "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["ids"]["doi"] == "10.1234/cached"
    assert target.read_bytes() == before


def test_card_fetch_uses_venue_pdf_from_pool(remote, capsys, tmp_path):
    with Database(user_paths().db) as db:
        db.conn.executescript("""
            DROP TABLE screenings;
            DROP TABLE papers;
            CREATE TABLE screenings (paper_id, run_date, card_no);
            CREATE TABLE papers (id, arxiv_id, doi, openreview_id, title, pdf_url);
            INSERT INTO papers VALUES (1, NULL, '10.1234/jmlr', NULL, 'Test paper abc',
                                       'https://jmlr.test/paper.pdf');
            INSERT INTO screenings VALUES (1, '2024-03-04', 1);
        """)
    get(remote, f"{s2.GRAPH}/paper/DOI:10.1234%2Fjmlr").respond(json=paper("abc"))
    remote.post(f"{s2.GRAPH}/paper/batch").respond(json=[None])
    get(remote, arxiv.API_URL).respond(content=EMPTY_ATOM)
    venue = get(remote, "https://jmlr.test/paper.pdf").respond(content=make_pdf())
    target = tmp_path / "output"
    assert main(["paper", "fetch", "2024-03-04/1", "--route", "ml", "--out", str(target)]) == 0
    meta = json.loads((target / "meta.json").read_text())
    assert meta["text_source"] == meta["figure_source"] == "venue_pdf"
    assert venue.call_count == 1
    output = capsys.readouterr().out
    assert output.splitlines()[0] == str(target.resolve())
    assert "  1           main" in output and "Main text (front matter through the conclusion): lines 1-" in output
    outline = json.loads((target / "outline.json").read_text())
    assert [(entry["id"], entry["kind"]) for entry in outline["sections"]] == [
        ("front", "front"), ("1", "main"), ("2", "main"), ("3", "main"), ("references", "references"),
    ]
    lines = (target / "paper.md").read_text().split("\n")
    assert lines[outline["sections"][1]["lines"][0] - 1].endswith("1 Introduction")


def test_card_fetch_on_ai4bio_uses_the_stored_pmc_id(remote, capsys, tmp_path):
    from paperglean.papers import pmc

    nature = (Path(__file__).parent / "fixtures" / "jats" / "nature-style.xml").read_bytes()
    with Database(user_paths().db) as db:
        db.conn.executescript("""
            DROP TABLE screenings;
            DROP TABLE papers;
            CREATE TABLE screenings (paper_id, run_date, card_no);
            CREATE TABLE papers (id, arxiv_id, doi, openreview_id, title, pdf_url, pmid, pmcid, preprint_doi);
            INSERT INTO papers VALUES (1, NULL, '10.1038/s00000-026-00001-x', NULL,
                                       'A synthetic sequence model for test genomes', NULL, '1', 'PMC100001', NULL);
            INSERT INTO screenings VALUES (1, '2026-12-01', 1);
        """)
    get(remote, f"{s2.GRAPH}/paper/DOI:10.1038%2Fs00000-026-00001-x").respond(json=paper("abc"))
    remote.post(f"{s2.GRAPH}/paper/batch").respond(json=[None])
    converter = get(remote, pmc.IDCONV).respond(json={"records": []})
    get(remote, f"{pmc.OPEN_DATA}/PMC100001.1/PMC100001.1.xml").respond(content=nature)
    get(remote, f"{pmc.OPEN_DATA}/").respond(content=(
        b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        b"<Contents><Key>PMC100001.1/PMC100001.1.xml</Key></Contents></ListBucketResult>"))
    target = tmp_path / "output"
    assert main(["paper", "fetch", "2026-12-01/1", "--route", "ai4bio", "--out", str(target)]) == 0
    meta = json.loads((target / "meta.json").read_text())
    assert (meta["route"], meta["text_source"], meta["text_version"]) == ("ai4bio", "pmc", "published")
    assert not converter.called
    capsys.readouterr()


def test_public_lookup_needs_no_selected_user(remote, capsys, isolated_home, monkeypatch):
    (isolated_home / "bob").mkdir()
    monkeypatch.delenv("PAPERGLEAN_USER")
    get(remote, f"{s2.GRAPH}/paper/abc").respond(json=paper("abc"))
    assert main(["paper", "show", "s2:abc", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ids"]["s2"] == "abc"
    assert main(["paper", "show", "2024-03-04/2"]) == 1
    assert "Select a PaperGlean user" in capsys.readouterr().err


def test_html_conversion_keeps_requested_elements():
    result = html_markdown(b"""<article><h1>Title</h1><p>Test <math alttext="x^2">ignored</math>.</p>
        <ol><li>First</li><li>Second</li></ol>
        <math alttext="f(x)" display="block"/>
        <table><thead><tr><th>Year</th><th>Value</th></tr></thead>
        <tbody><tr><td>2024</td><td>2</td></tr></tbody></table>
        <figure><figcaption>Figure 1: Results.</figcaption></figure></article>""")
    for expected in ("# Title", "Test $x^2$.", "1. First\n2. Second", "$$f(x)$$",
                     "| Year | Value |\n| --- | --- |\n| 2024 | 2 |", "\nFigure 1: Results."):
        assert expected in result


def test_fetch_html_downloads_pdf_for_figures_and_stops(remote, capsys, tmp_path, monkeypatch):
    from paperglean.papers import fulltext

    target = tmp_path / "output"
    stale = target / "figures"
    stale.mkdir(parents=True)
    (stale / "obsolete.png").touch()
    (target / "keep.txt").touch()
    get(remote, arxiv.API_URL).respond(content=ATOM)
    remote.post(f"{s2.GRAPH}/paper/batch").respond(json=[{
        "paperId": "atom", "citationCount": 2, "openAccessPdf": {"url": "https://example.test/unused.pdf"},
    }])
    get(remote, "https://arxiv.org/html/1706.03762").respond(content=b"<article><h1>Paper body</h1></article>")
    document = b"%PDF-test"
    arxiv_pdf = get(remote, "https://arxiv.org/pdf/1706.03762").respond(content=document)
    rendered = []

    class Parser:
        def parse(self, data):
            assert data == document
            return SimpleNamespace(pages=[
                SimpleNamespace(page_num=1, markdown="Testing", text="No figure"),
                SimpleNamespace(
                    page_num=2, markdown="Body",
                    text="Figure 3. The first sentence. More text.\n\n    Fig. 4: Second caption.",
                ),
            ])

        def screenshot(self, path, *, page_numbers):
            rendered.extend(page_numbers)
            assert Path(path).read_bytes() == document
            return [SimpleNamespace(page_num=2, image_bytes=b"png")]

    monkeypatch.setattr(fulltext, "pdf_parser", Parser)
    assert main(["paper", "fetch", "arxiv:1706.03762", "--route", "ml", "--out", str(target)]) == 0
    assert capsys.readouterr().out.splitlines()[0] == str(target.resolve())
    assert arxiv_pdf.call_count == 1 and rendered == [2]
    assert (target / "paper.md").read_text() == "# Paper body\n"
    assert (target / "keep.txt").is_file()
    assert sorted(path.name for path in stale.iterdir()) == ["index.json", "page-2.png"]
    assert json.loads((stale / "index.json").read_text()) == [
        {"figure": "Figure 3", "page": 2, "caption": "The first sentence.", "file": "figures/page-2.png"},
        {"figure": "Figure 4", "page": 2, "caption": "Second caption.", "file": "figures/page-2.png"},
    ]
    data = json.loads((target / "meta.json").read_text())
    assert data["text_source"] == "arxiv_html" and data["figure_source"] == "arxiv_pdf"


def test_fetch_openreview_pdf_stops_after_success(remote, capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(openreview, "cached_token", lambda **_kwargs: "offline-example")
    get(remote, f"{openreview.API_URL}/notes", id="forum01", details="replies").respond(403)
    get(remote, f"{openreview.API_URL}/notes").respond(json={"notes": [OPENREVIEW_NOTE]})
    arxiv_search = get(remote, arxiv.API_URL).respond(content=EMPTY_ATOM)
    pdf = remote.get(f"{openreview.API_URL}/pdf?id=forum01").respond(
        302, headers={"Location": "https://files.example.test/forum01.pdf"},
    )
    redirected = remote.get("https://files.example.test/forum01.pdf").respond(content=make_pdf())
    target = tmp_path / "output"
    assert main(["paper", "fetch", "openreview:forum01", "--route", "ml", "--out", str(target)]) == 0
    meta = json.loads((target / "meta.json").read_text())
    assert meta["text_source"] == meta["figure_source"] == "openreview_pdf"
    assert meta["failures"]["openreview_rating"] == "OpenReview: HTTP 403"
    assert pdf.call_count == redirected.call_count == 1
    assert pdf.calls.last.request.headers["authorization"] == "Bearer offline-example"
    assert pdf.calls.last.request.headers["accept-encoding"] == "identity"
    assert "authorization" not in arxiv_search.calls.last.request.headers
    assert "authorization" not in redirected.calls.last.request.headers
    assert remote.calls.last.request.url.host == "files.example.test"
    assert capsys.readouterr().out.splitlines()[0] == str(target.resolve())


@pytest.mark.parametrize(("status", "venue_url"), [
    (None, "https://openreview.net/pdf?id=forum01"),
    (401, "https://openreview.net/pdf/hash.pdf"),
    (403, "https://www.openreview.net/pdf/hash.pdf"),
])
def test_openreview_pdf_auth_failure_is_transient(remote, monkeypatch, status, venue_url):
    def token():
        if status is None:
            raise OpenReviewAuthError("Missing token")
        return "offline-example"

    monkeypatch.setattr(openreview, "cached_token", token)
    api_pdf = remote.get(f"{openreview.API_URL}/pdf?id=forum01").respond(status or 403)
    venue_pdf = remote.get(venue_url).respond(403)
    mirror_url = "https://mirror.test/forum01.pdf"
    mirror = remote.get(mirror_url).respond(content=make_pdf())
    record = SourceRecord(
        source="openreview", source_id="forum01", openreview_id="forum01", bucket=Bucket.CONFERENCE,
        title="OpenReview paper", abstract="", authors=(), paper_date=None,
        url="https://openreview.net/forum?id=forum01", raw={"venue_pdf": venue_url, "s2_pdf": mirror_url},
    )
    settings = load_settings()
    failures = {}
    with http_client(settings) as client:
        result = list(documents(client, record, settings, failures, route="ml"))

    assert [document.source for document in result] == ["s2_pdf"]
    assert "venue_pdf" not in failures
    assert not venue_pdf.called
    failure = failures["openreview_pdf"]
    assert is_transient(failure)
    assert LOGIN_COMMAND in str(failure)
    if status is None:
        assert not api_pdf.called
    else:
        assert f"HTTP {status}" in str(failure)
        assert api_pdf.call_count == 1
        assert api_pdf.calls.last.request.headers["authorization"] == "Bearer offline-example"
    assert "authorization" not in mirror.calls.last.request.headers


def test_fetch_html_survives_missing_pdf_and_removes_old_figures(remote, capsys, tmp_path):
    get(remote, arxiv.API_URL).respond(content=ATOM)
    remote.post(f"{s2.GRAPH}/paper/batch").respond(json=[{"paperId": "atom"}])
    get(remote, "https://arxiv.org/html/1706.03762").respond(content=b"<article><p>HTML body.</p></article>")
    get(remote, "https://arxiv.org/pdf/1706.03762").respond(404)
    get(remote, f"{openalex.WORKS}/doi:10.48550/arXiv.1706.03762").respond(404)
    (tmp_path / "figures").mkdir()
    assert main(["paper", "fetch", "arxiv:1706.03762", "--route", "ml", "--out", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "meta.json").read_text())
    assert data["text_source"] == "arxiv_html" and data["figure_source"] is None
    assert data["failures"]["figures"] == "no usable PDF"
    assert not (tmp_path / "figures").exists()
    assert capsys.readouterr().out.splitlines()[0] == str(tmp_path.resolve())


def test_fetch_reports_every_failed_text_step(remote, capsys, tmp_path):
    get(remote, arxiv.API_URL).respond(content=EMPTY_ATOM)
    get(remote, f"{s2.GRAPH}/paper/abc").respond(json=paper("abc"))
    assert main(["paper", "fetch", "s2:abc", "--route", "ml", "--out", str(tmp_path / "absent")]) == 1
    error = capsys.readouterr().err
    assert all(f"{step}:" in error for step in ("arxiv_html", "arxiv_pdf", "openreview_pdf", "openalex_pdf", "s2_pdf"))
    assert not (tmp_path / "absent").exists()
