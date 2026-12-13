"""The full-text fetcher registry, its configurable order, and the OpenAlex fetcher."""

import json
import logging
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
import respx

from fixtures.extract.make_pdf import make_pdf
from paperglean.cli import main
from paperglean.config import ConfigError, load_settings
from paperglean.extract.sections import extract_paper
from paperglean.models import Bucket, SourceRecord, Status
from paperglean.papers import arxiv, fetchers, openalex, s2, standalone
from paperglean.papers.config import DEFAULT_FETCH_ROUTES, PaperSettings
from paperglean.papers.fetchers import Document, register_fetcher, registered_fetchers, unregister_fetcher
from paperglean.papers.fulltext import documents, http_client, is_transient
from paperglean.paths import user_paths
from paperglean.store.db import Database

ATOM = Path(__file__).with_name("fixtures").joinpath("sources/arxiv.xml").read_bytes()
TITLE = "A Synthetic Paper"
VENUE_PDF = "https://venue.test/paper.pdf"
S2_PDF = "https://mirror.test/paper.pdf"
OA_PDF = "https://oa.test/paper.pdf"


@pytest.fixture
def remote():
    with respx.mock(assert_all_mocked=True, assert_all_called=False) as router:
        yield router


@pytest.fixture
def register():
    """Register fetchers for one test and remove them afterwards."""
    added = []

    def add(name, func):
        register_fetcher(name, func)
        added.append(name)
        return func

    yield add
    for name in added:
        unregister_fetcher(name)


def record(**changes) -> SourceRecord:
    base = SourceRecord(
        source="fixture", source_id="1", bucket=Bucket.JOURNAL, title=TITLE, abstract="", authors=(),
        paper_date=date(2024, 12, 1), url="https://example.test/1",
    )
    return replace(base, **changes)


def run(paper: SourceRecord, *, order=None, env=None, settings=None):
    settings = settings or PaperSettings(env=env or {})
    failures = {}
    with http_client(settings) as client:
        found = list(documents(client, paper, settings, failures, route="ml", order=order))
    return found, failures


def ml_only(*names):
    return PaperSettings(fetch_routes={"ml": names, "ai4bio": DEFAULT_FETCH_ROUTES["ai4bio"]})


def test_builtin_fetchers_register_in_default_order():
    assert registered_fetchers()[:6] == DEFAULT_FETCH_ROUTES["ml"]
    assert set(DEFAULT_FETCH_ROUTES["ai4bio"]) <= set(registered_fetchers())
    assert PaperSettings().fetch_routes == DEFAULT_FETCH_ROUTES


@pytest.mark.parametrize("name", ["Bad", "1st", "with-dash", "", "arxiv_html"])
def test_register_rejects_invalid_and_duplicate_names(name):
    with pytest.raises(ValueError, match="Invalid fetcher name|already registered"):
        register_fetcher(name, lambda ctx: None)


def test_order_decides_which_source_wins_and_skips_unlisted_fetchers(remote):
    html = remote.get("https://arxiv.org/html/2412.00001").respond(200, content=b"<article><p>HTML</p></article>")
    venue = remote.get(VENUE_PDF).respond(200, content=make_pdf())
    mirror = remote.get(S2_PDF).respond(200, content=make_pdf())
    paper = record(arxiv_id="2412.00001", raw={"venue_pdf": VENUE_PDF, "s2_pdf": S2_PDF})

    found, failures = run(paper, order=["s2_pdf", "venue_pdf"])
    assert [document.source for document in found] == ["s2_pdf", "venue_pdf"]
    assert failures == {} and not html.called

    found, _ = run(paper, settings=ml_only("venue_pdf"))
    assert [document.source for document in found] == ["venue_pdf"]
    assert venue.call_count == 2 and mirror.call_count == 1 and not html.called


def test_title_lookup_waits_for_an_arxiv_fetcher(remote):
    lookup = remote.get(url__startswith=arxiv.API_URL).respond(200, content=ATOM)
    remote.get(VENUE_PDF).respond(200, content=make_pdf())
    remote.get(S2_PDF).respond(200, content=make_pdf())
    paper = record(raw={"venue_pdf": VENUE_PDF, "s2_pdf": S2_PDF})
    settings = ml_only("venue_pdf", "arxiv_html", "arxiv_pdf")
    failures = {}
    with http_client(settings) as client:
        first = next(documents(client, paper, settings, failures, route="ml"))
    assert first.source == "venue_pdf" and not lookup.called

    found, failures = run(record(raw={"venue_pdf": "https://venue.test/missing.pdf", "s2_pdf": S2_PDF}),
                          order=["venue_pdf", "s2_pdf"])
    assert [document.source for document in found] == ["s2_pdf"]
    assert set(failures) == {"venue_pdf"} and not lookup.called


def test_failed_title_lookup_is_recorded_only_for_fetchers_that_asked(remote):
    remote.get(url__startswith=arxiv.API_URL).respond(503)
    remote.get(S2_PDF).respond(200, content=make_pdf())
    found, failures = run(record(raw={"s2_pdf": S2_PDF}), order=["arxiv_pdf", "s2_pdf"])
    assert [document.source for document in found] == ["s2_pdf"]
    assert set(failures) == {"arxiv_pdf"} and is_transient(failures["arxiv_pdf"])


def test_custom_fetcher_participates_by_name(register, remote):
    calls = []

    def notes(ctx):
        calls.append(ctx.record.title)
        return Document("anything", "# Custom text")

    register("test_notes", notes)
    found, failures = run(record(), order=["test_notes"])
    assert [(document.source, document.markdown) for document in found] == [("test_notes", "# Custom text")]
    assert calls == [TITLE] and failures == {}

    register("test_pdf", lambda ctx: make_pdf())
    found, _ = run(record(), order=["test_pdf"])
    assert found[0].source == "test_pdf" and found[0].pdf.startswith(b"%PDF") and found[0].pages


def test_buggy_fetcher_is_transient_and_the_chain_continues(register, remote, caplog):
    def broken(ctx):
        raise RuntimeError("plugin bug")

    register("test_broken", broken)
    register("test_wrong_type", lambda ctx: "not bytes")
    remote.get(VENUE_PDF).respond(200, content=make_pdf())
    with caplog.at_level(logging.WARNING):
        found, failures = run(record(raw={"venue_pdf": VENUE_PDF}),
                              order=["test_broken", "test_wrong_type", "venue_pdf"])
    assert [document.source for document in found] == ["venue_pdf"]
    assert is_transient(failures["test_broken"]) and "plugin bug" in str(failures["test_broken"])
    assert is_transient(failures["test_wrong_type"])
    assert "test_broken" in caplog.text


def test_screening_retries_a_paper_whose_fetcher_crashed(register, remote):
    register("test_broken", lambda ctx: 1 / 0)
    settings = load_settings()
    settings = replace(settings, fulltext=replace(settings.fulltext, routes={"ml": ("test_broken",), "ai4bio": ()}))
    with Database(":memory:") as db, http_client(settings) as client:
        paper_id = db.upsert_paper(record(source="journal"))
        db.set_status(paper_id, Status.EMBEDDED)
        assert extract_paper(db, client, settings, paper_id) is None
        assert db.get_paper(paper_id).status == Status.EMBEDDED
        assert not db.conn.execute("SELECT 1 FROM extractions").fetchone()


def test_documents_rejects_unknown_order():
    with pytest.raises(ValueError, match=r"Unknown full-text fetcher 'nope'; registered fetchers: arxiv_html"):
        run(record(), order=["nope"])


# OpenAlex


def work(*urls, **fields):
    locations = [{"pdf_url": url} for url in urls]
    return {"id": "https://openalex.org/W1", "title": TITLE, "best_oa_location": locations[0] if locations else None,
            "primary_location": {"pdf_url": None}, "locations": locations, **fields}


def test_openalex_doi_hit_uses_best_open_access_pdf(remote):
    api = remote.get(f"{openalex.WORKS}/doi:10.1234/abc").respond(200, json=work(
        OA_PDF, "https://openreview.net/pdf?id=x", OA_PDF,
    ))
    pdf = remote.get(OA_PDF).respond(200, content=make_pdf())
    found, failures = run(record(doi="10.1234/abc"), order=["openalex_pdf"])
    assert [document.source for document in found] == ["openalex_pdf"] and failures == {}
    assert api.call_count == pdf.call_count == 1
    params = api.calls.last.request.url.params
    assert "api_key" not in params and "mailto" not in params and "select" in params


def test_openalex_sends_api_key_only_when_configured(remote):
    api = remote.get(f"{openalex.WORKS}/doi:10.1234/abc").respond(200, json=work(OA_PDF))
    remote.get(OA_PDF).respond(200, content=make_pdf())
    run(record(doi="10.1234/abc"), order=["openalex_pdf"], env={"OPENALEX_API_KEY": "offline-key"})
    assert api.calls.last.request.url.params["api_key"] == "offline-key"


def test_openalex_prefers_the_openalex_id_of_a_record_from_openalex_search(remote):
    by_id = remote.get(f"{openalex.WORKS}/W4300000002").respond(200, json=work(OA_PDF))
    by_doi = remote.get(url__regex=rf"^{openalex.WORKS}/doi:")
    remote.get(OA_PDF).respond(200, content=make_pdf())
    found, _ = run(record(doi="10.1234/abc", openalex_id="W4300000002"), order=["openalex_pdf"])
    assert found[0].source == "openalex_pdf" and by_id.called and not by_doi.called


def test_fetchers_have_descriptions_that_default_to_their_name():
    assert fetchers.fetcher_description("arxiv_pdf") == "arXiv PDF"
    assert fetchers.fetcher_description("openalex_pdf") == "open-access PDF found by OpenAlex"
    register_fetcher("plain_pdf", lambda ctx: None)
    register_fetcher("described_pdf", lambda ctx: None, description="  A   library's PDF ")
    try:
        assert fetchers.fetcher_description("plain_pdf") == "plain_pdf"
        assert fetchers.fetcher_description("described_pdf") == "A library's PDF"
        with pytest.raises(TypeError, match="needs a description string"):
            register_fetcher("bad_pdf", lambda ctx: None, description=None)
        with pytest.raises(ValueError, match="Unknown full-text fetcher 'nope'"):
            fetchers.fetcher_description("nope")
    finally:
        unregister_fetcher("plain_pdf")
        unregister_fetcher("described_pdf")
    assert "described_pdf" not in fetchers._DESCRIPTIONS


def test_openalex_uses_known_arxiv_doi_without_title_lookup(remote):
    lookup = remote.get(url__startswith=arxiv.API_URL).respond(200, content=ATOM)
    api = remote.get(f"{openalex.WORKS}/doi:10.48550/arXiv.2412.00001").respond(200, json=work(OA_PDF))
    remote.get(OA_PDF).respond(200, content=make_pdf())
    found, _ = run(record(arxiv_id="2412.00001v2"), order=["openalex_pdf"])
    assert found[0].source == "openalex_pdf" and api.called and not lookup.called


@pytest.mark.parametrize(("titles", "matched"), [
    (["A Synthetic Paper: Extended", "a synthetic  paper"], True),
    (["A Synthetic Paper: Extended"], False),
])
def test_openalex_title_search_accepts_only_exact_matches(remote, titles, matched):
    results = [work(f"https://oa.test/{index}.pdf", title=title) for index, title in enumerate(titles)]
    search = remote.get(url__regex=rf"^{openalex.WORKS}\?").respond(200, json={"results": results})
    remote.get(url__startswith="https://oa.test/").respond(200, content=make_pdf())
    found, failures = run(record(), order=["openalex_pdf"])
    assert search.calls.last.request.url.params["search"] == TITLE
    if matched:
        assert found[0].source == "openalex_pdf"
        assert remote.calls.last.request.url == "https://oa.test/1.pdf"
    else:
        assert found == []
        assert str(failures["openalex_pdf"]) == "no matching OpenAlex work"
        assert not is_transient(failures["openalex_pdf"])


def test_openalex_missing_work_is_permanent(remote):
    remote.get(f"{openalex.WORKS}/doi:10.1234/abc").respond(404)
    _, failures = run(record(doi="10.1234/abc"), order=["openalex_pdf"])
    assert str(failures["openalex_pdf"]) == "no matching OpenAlex work"
    assert not is_transient(failures["openalex_pdf"])


def test_openalex_server_error_is_transient(remote):
    remote.get(f"{openalex.WORKS}/doi:10.1234/abc").respond(503)
    _, failures = run(record(doi="10.1234/abc"), order=["openalex_pdf"])
    assert str(failures["openalex_pdf"]).startswith("OpenAlex: HTTP 503")
    assert is_transient(failures["openalex_pdf"])


@pytest.mark.parametrize("urls", [(), ("https://openreview.net/pdf?id=x", "https://www.openreview.net/pdf/a.pdf")])
def test_openalex_without_a_usable_pdf_is_permanent(remote, urls):
    remote.get(f"{openalex.WORKS}/doi:10.1234/abc").respond(200, json=work(*urls))
    _, failures = run(record(doi="10.1234/abc"), order=["openalex_pdf"])
    assert str(failures["openalex_pdf"]) == "no open-access PDF in OpenAlex"
    assert not is_transient(failures["openalex_pdf"])


def test_openalex_tries_at_most_three_candidates(remote):
    urls = [f"https://oa.test/{index}.pdf" for index in range(5)]
    remote.get(f"{openalex.WORKS}/doi:10.1234/abc").respond(200, json=work(*urls))
    downloads = remote.get(url__startswith="https://oa.test/").respond(404)
    _, failures = run(record(doi="10.1234/abc"), order=["openalex_pdf"])
    assert downloads.call_count == fetchers.OPENALEX_CANDIDATES == 3
    assert str(failures["openalex_pdf"]) == "HTTP 404; HTTP 404; HTTP 404"


def test_openalex_skips_pdfs_an_earlier_fetcher_tried(remote):
    remote.get(f"{openalex.WORKS}/doi:10.1234/abc").respond(200, json=work(VENUE_PDF, OA_PDF))
    venue = remote.get(VENUE_PDF).respond(404)
    remote.get(OA_PDF).respond(200, content=make_pdf())
    found, failures = run(record(doi="10.1234/abc", raw={"venue_pdf": VENUE_PDF}), order=["venue_pdf", "openalex_pdf"])
    assert [document.source for document in found] == ["openalex_pdf"]
    assert venue.call_count == 1 and set(failures) == {"venue_pdf"}


# Settings


def test_settings_default_and_user_fetch_routes():
    settings = load_settings()
    assert dict(settings.fetch_routes) == dict(DEFAULT_FETCH_ROUTES) and settings.fulltext.retry_days == 56
    user_paths().user_settings.write_text("fulltext:\n  ai4bio: [openalex_pdf, arxiv_pdf]\n  retry_days: 30\n")
    settings = load_settings()
    assert settings.fetch_routes["ai4bio"] == ("openalex_pdf", "arxiv_pdf") and settings.fulltext.retry_days == 30
    assert settings.fetch_routes["ml"] == DEFAULT_FETCH_ROUTES["ml"]
    assert dict(load_settings(shared_only=True).fetch_routes) == dict(DEFAULT_FETCH_ROUTES)


@pytest.mark.parametrize(("value", "message"), [
    ("ml: [arxiv_pdf, unknown_pdf]", r"fulltext\.ml: Unknown full-text fetcher 'unknown_pdf'; registered fetchers: arxiv_html, "),
    ("ai4bio: [pmc, pmc]", r"fulltext\.ai4bio: lists fetcher 'pmc' more than once"),
    ("ml: []", r"fulltext\.ml: must be a nonempty list"),
    ("ai4bio: pmc", r"fulltext\.ai4bio: must be a nonempty list"),
    ("ml: [1]", r"fulltext\.ml: must list fetcher names"),
    ("order: [arxiv_pdf]", r"fulltext contains unknown parameters: order"),
    ("retry_days: -1", r"fulltext\.retry_days"),
])
def test_settings_reject_invalid_fetch_routes(value, message):
    user_paths().user_settings.write_text(f"fulltext:\n  {value}\n")
    with pytest.raises(ConfigError, match=message):
        load_settings()


def test_openalex_key_is_read_from_shared_env(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "offline-key")
    assert load_settings().env["OPENALEX_API_KEY"] == "offline-key"


# Command line and paper-server


def test_fetch_via_runs_only_the_named_fetchers(remote, capsys, tmp_path):
    remote.get(url__startswith=arxiv.API_URL).respond(200, content=ATOM)
    remote.post(f"{s2.GRAPH}/paper/batch").respond(200, json=[{"paperId": "atom"}])
    html = remote.get("https://arxiv.org/html/1706.03762").respond(200, content=b"<article><p>HTML</p></article>")
    remote.get("https://arxiv.org/pdf/1706.03762").respond(200, content=make_pdf())
    target = tmp_path / "out"
    assert main(["paper", "fetch", "arxiv:1706.03762", "--route", "ml", "--via", "arxiv_pdf", "--via", "arxiv_html",
                 "--out", str(target)]) == 0
    meta = json.loads((target / "meta.json").read_text())
    assert meta["text_source"] == meta["figure_source"] == "arxiv_pdf"
    assert (meta["route"], meta["text_version"]) == ("ml", "preprint")
    assert not html.called
    capsys.readouterr()

    assert main(["paper", "fetch", "arxiv:1706.03762", "--route", "ml", "--via", "nope",
                 "--out", str(tmp_path / "x")]) == 1
    assert "via: Unknown full-text fetcher 'nope'" in capsys.readouterr().err
    assert not (tmp_path / "x").exists()


def test_fetch_records_an_arxiv_id_found_by_title(remote, tmp_path):
    from paperglean.papers.fulltext import fetch

    remote.get(url__startswith=arxiv.API_URL).respond(200, content=ATOM)
    remote.get("https://arxiv.org/html/1706.03762v7").respond(200, content=b"<article><p>HTML</p></article>")
    remote.get("https://arxiv.org/pdf/1706.03762v7").respond(404)
    paper = record(title="Attention Is All You Need")
    metadata = {"ids": {}}
    fetch(paper, metadata, ml_only("arxiv_html", "arxiv_pdf"), tmp_path, route="ml")
    assert metadata["ids"]["arxiv"] == "1706.03762v7"
    assert json.loads((tmp_path / "meta.json").read_text())["ids"]["arxiv"] == "1706.03762v7"


def test_paper_server_fetch_routes(tmp_path, monkeypatch):
    assert standalone.fetch_routes(tmp_path) == dict(DEFAULT_FETCH_ROUTES)
    (tmp_path / ".env").write_text("PAPER_FETCH_ORDER_AI4BIO= pmc , s2_pdf\nOPENALEX_API_KEY=offline-key\n")
    assert standalone.fetch_routes(tmp_path) == {"ml": DEFAULT_FETCH_ROUTES["ml"], "ai4bio": ("pmc", "s2_pdf")}
    settings = standalone._settings(tmp_path)
    assert settings.fetch_routes["ai4bio"] == ("pmc", "s2_pdf") and settings.env["OPENALEX_API_KEY"] == "offline-key"
    monkeypatch.setenv("PAPER_FETCH_ORDER_ML", "arxiv_pdf")
    assert standalone.fetch_routes(tmp_path)["ml"] == ("arxiv_pdf",)
    monkeypatch.setenv("PAPER_FETCH_ORDER_ML", "arxiv_pdf,unknown_pdf")
    with pytest.raises(ValueError, match=r"PAPER_FETCH_ORDER_ML: Unknown full-text fetcher 'unknown_pdf'"):
        standalone.fetch_routes(tmp_path)
    monkeypatch.delenv("PAPER_FETCH_ORDER_ML")
    monkeypatch.setenv("PAPER_FETCH_ORDER", "arxiv_pdf")
    with pytest.raises(ValueError, match="PAPER_FETCH_ORDER: replaced by PAPER_FETCH_ORDER_ML and PAPER_FETCH_ORDER_AI4BIO"):
        standalone.fetch_routes(tmp_path)


# Fetcher plugins


def test_fetcher_hosts_are_paced_unless_already_paced():
    from paperglean.papers import rate

    register_fetcher("lib_pdf", lambda ctx: None, hosts={"lib.example": 3.0, "arxiv.org": 1.0})
    try:
        assert rate.SERVICES["fetcher_lib_pdf"] == ({"lib.example"}, 3.0)
        assert rate._SERVICE_BY_HOST["arxiv.org"] == "arxiv_web"
        with pytest.raises(ValueError, match="positive interval"):
            register_fetcher("bad_pdf", lambda ctx: None, hosts={"bad.example": 0})
        assert "bad_pdf" not in registered_fetchers()
    finally:
        unregister_fetcher("lib_pdf")


PLUGIN_FETCHER = '''
from paperglean.plugin import fetcher

@fetcher("lib_pdf", hosts={"lib.example": 1.0})
def lib_pdf(ctx):
    return ctx.download(f"https://lib.example/{ctx.record.arxiv_id}.pdf", "no arXiv ID")
'''


def test_shared_plugin_fetcher_runs_in_paper_fetch_and_settings(remote, capsys, tmp_path):
    from paperglean.paths import shared_paths

    plugins = shared_paths().plugins
    plugins.mkdir(parents=True)
    (plugins / "library.py").write_text(PLUGIN_FETCHER)
    remote.get(url__startswith=arxiv.API_URL).respond(200, content=ATOM)
    remote.post(f"{s2.GRAPH}/paper/batch").respond(200, json=[{"paperId": "atom"}])
    remote.get("https://lib.example/1706.03762.pdf").respond(200, content=make_pdf())
    target = tmp_path / "out"
    try:
        assert main(["paper", "fetch", "arxiv:1706.03762", "--route", "ml", "--via", "lib_pdf",
                     "--out", str(target)]) == 0
        meta = json.loads((target / "meta.json").read_text())
        assert (meta["text_source"], meta["text_version"]) == ("lib_pdf", None)
        user_paths().user_settings.write_text("fulltext:\n  ml: [lib_pdf, arxiv_pdf]\n")
        assert load_settings(credentials=False).fetch_routes["ml"] == ("lib_pdf", "arxiv_pdf")
    finally:
        unregister_fetcher("lib_pdf")
    capsys.readouterr()


def test_paper_server_loads_fetcher_plugins_and_reports_broken_ones(tmp_path):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "good.py").write_text(
        "from paperglean.papers.fetchers import fetcher\n\n@fetcher('server_pdf')\ndef server_pdf(ctx):\n    return None\n"
    )
    (plugins / "broken.py").write_text("raise RuntimeError('boom')\n")
    (tmp_path / ".env").write_text("PAPER_FETCH_ORDER_ML=server_pdf,s2_pdf\n")
    try:
        errors = standalone.load_server_plugins(tmp_path)
        assert [(error.path.name, error.message) for error in errors] == [("broken.py", "RuntimeError: boom")]
        assert standalone.fetch_routes(tmp_path)["ml"] == ("server_pdf", "s2_pdf")
    finally:
        unregister_fetcher("server_pdf")
