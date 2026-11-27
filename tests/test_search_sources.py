"""Registered search sources: built-ins, plugins, the CLI, check, paper-server and the testing helper."""

import json
import shutil
import textwrap
from datetime import date
from types import SimpleNamespace

import httpx
import pytest
import respx

from paperglean import check
from paperglean.cli import main
from paperglean.papers import plugins, rate, s2, search_sources, standalone
from paperglean.papers.config import PaperSettings
from paperglean.papers.errors import SourceError
from paperglean.papers.search_sources import SearchContext, register_source, unregister_source
from paperglean.papers.service import PaperService
from paperglean.paths import RESOURCES, shared_paths
from paperglean.plugin import search_source
from paperglean.testing import MockHTTP, UnexpectedRequest, plugin_scope, run_search

EXAMPLE = RESOURCES / "plugins" / "example_search.py"
API = "https://catalog.example.org/api/v1/search"
BUILTINS = ("arxiv", "openreview", "s2", "pubmed")
SECRET = "fake-catalog-key-123"
HITS = {"results": [
    {"id": 1, "title": "Older paper", "published": "2023-05-01", "doi": "10.1234/old", "authors": ["A. Old"]},
    {"id": 2, "title": "Newer paper", "published": "2026-02-03", "doi": "10.1234/new", "journal": "J. Ex.",
     "abstract": "An abstract.", "url": "https://catalog.example.org/record/2"},
    {"id": 3, "title": "", "published": "2026-01-01"},
    {"id": 4, "title": "Undated paper", "arxiv": "2401.00001"},
]}


def _service(env=None) -> PaperService:
    settings = PaperSettings(env=env or {})
    return PaperService(lambda refs: settings)


# Registry


def test_builtin_sources_are_registered_in_order_with_their_descriptions():
    assert search_sources.registered_sources()[:4] == BUILTINS
    assert [source.description for source in search_sources.by_default_first()[:4]] == [
        "Semantic Scholar (broad)", "arXiv (preprints)", "OpenReview (conference submissions, including under review)",
        "PubMed (biomedicine)",
    ]
    for name in BUILTINS:
        registration = plugins.registration("search source", name)
        assert registration.origin == plugins.BUILTIN and registration.env == ()


def test_unknown_source_error_lists_the_registered_sources():
    with pytest.raises(ValueError, match="^Unknown source bogus; use one of arxiv, openreview, s2, pubmed$"):
        _service().search("bogus", "x", since=None, sort="relevance", limit=10)
    with plugin_scope() as scope:
        scope.load(EXAMPLE)
        with pytest.raises(ValueError, match="use one of arxiv, openreview, s2, pubmed, example_catalog$"):
            _service().search("bogus", "x", since=None, sort="relevance", limit=10)


def test_unknown_source_error_names_plugins_that_failed_to_load(tmp_path):
    (tmp_path / "broken.py").write_text("raise RuntimeError('no luck')\n")
    with plugin_scope():
        plugins.load_plugins(tmp_path, package="search_test_plugins")
        with pytest.raises(ValueError, match=r"plugins failed to load: .*broken\.py"):
            search_sources.get_source("bogus")


def test_registration_validates_names_callables_and_duplicates():
    def source(ctx):
        return []

    with plugin_scope():
        with pytest.raises(ValueError, match="Invalid search source name"):
            register_source("Bad-Name", source)
        with pytest.raises(TypeError, match="must be callable"):
            register_source("not_callable", "nope")
        with pytest.raises(ValueError, match=r"already registered \(built-in\)"):
            register_source("s2", source)
        with pytest.raises(ValueError, match="invalid environment variable name"):
            register_source("bad_env", source, env=("lower",))
        with pytest.raises(ValueError, match="positive interval"):
            register_source("bad_host", source, hosts={"x.example": 0})
        register_source("mine", source, hosts={"Mine.Example": 2}, env="MINE_KEY")
        assert rate.SERVICES["search_mine"] == ({"mine.example"}, 2.0)
        assert search_sources.get_source("mine").description == "mine"
        assert plugins.registration("search source", "mine").env == ("MINE_KEY",)
        unregister_source("mine")
        assert "mine" not in search_sources.registered_sources()
        assert plugins.registration("search source", "mine") is None
    assert "search_mine" not in rate.SERVICES


def test_a_plugin_that_fails_to_import_leaves_no_source_behind(tmp_path):
    (tmp_path / "half.py").write_text(textwrap.dedent("""
        from paperglean.plugin import search_source

        @search_source("half", description="Half (registers, then fails)")
        def half(ctx):
            return []

        raise RuntimeError("broken after registering")
    """))
    with plugin_scope():
        errors = plugins.load_plugins(tmp_path, package="search_test_plugins")
        assert [error.message for error in errors] == ["RuntimeError: broken after registering"]
        assert "half" not in search_sources.registered_sources()
        assert plugins.registration("search source", "half") is None


# Running a source


def test_run_source_reads_at_most_max_results_and_accepts_generators_and_none():
    calls = []

    @search_source("counting")
    def counting(ctx):
        for index in range(1000):
            calls.append(index)
            yield ctx.record(title=f"Paper {index}", url=f"https://example.org/{index}")

    try:
        records = search_sources.run_source(SearchContext("counting", "x", max_results=3))
        assert [record.title for record in records] == ["Paper 0", "Paper 1", "Paper 2"] and len(calls) == 3
        assert records[0].source == "counting" and records[0].source_id == "https://example.org/0"
        register_source("nothing", lambda ctx: None)
        assert search_sources.run_source(SearchContext("nothing", "x")) == []
    finally:
        unregister_source("counting")
        unregister_source("nothing")


def test_run_source_hides_urls_in_http_errors_and_rejects_foreign_results():
    with plugin_scope():
        register_source("leaky", lambda ctx: ctx.client.get(f"https://leaky.example/s?key={SECRET}").raise_for_status())
        register_source("offline", lambda ctx: ctx.client.get("https://offline.example/s"))
        register_source("wrong", lambda ctx: [{"title": "a dict"}])
        with respx.mock:
            respx.get("https://leaky.example/s").respond(503)
            respx.get("https://offline.example/s").mock(side_effect=httpx.ConnectError("refused"))
            with pytest.raises(SourceError) as failure:
                search_sources.run_source(SearchContext("leaky", "x"))
            assert str(failure.value) == "leaky: HTTP 503" and failure.value.status == 503
            with pytest.raises(SourceError, match=r"^offline: request failed \(ConnectError\)$"):
                search_sources.run_source(SearchContext("offline", "x"))
        with pytest.raises(TypeError, match="returned dict; return SourceRecord objects"):
            search_sources.run_source(SearchContext("wrong", "x"))


def test_context_client_is_paced_and_closed(source_clock):
    with plugin_scope():
        clients = []

        def source(ctx):
            clients.append(ctx.client)
            ctx.client.get("https://paced.example/s")
            return []

        register_source("paced", source, hosts={"paced.example": 3.0})
        with respx.mock:
            route = respx.get("https://paced.example/s").respond(json={"title": "x"})
            search_sources.run_source(SearchContext("paced", "x"))
            search_sources.run_source(SearchContext("paced", "x"))
        assert route.call_count == 2 and all(client.is_closed for client in clients)
        assert route.calls.last.request.headers["user-agent"] == rate.USER_AGENT
        assert source_clock.waits == [3.0]


def test_service_applies_since_sort_limit_and_citation_counts_to_a_plugin_source():
    with plugin_scope() as scope, respx.mock:
        scope.load(EXAMPLE)
        catalog = respx.get(API).respond(json=HITS)
        batch = respx.post(f"{s2.GRAPH}/paper/batch").respond(json=[
            {"paperId": "old", "citationCount": 50}, {"paperId": "new", "citationCount": 5},
        ])
        listing = _service({"EXAMPLE_CATALOG_API_KEY": SECRET}).search(
            "example_catalog", "graph networks", since=2023, sort="citations", limit=1,
        )
    assert [record.title for record in listing.results] == ["Older paper"]
    assert listing.results[0].citation_count == 50 and listing.notices == []
    params = catalog.calls.last.request.url.params
    assert (params["q"], params["from_year"], params["rows"]) == ("graph networks", "2023", "100")
    assert catalog.calls.last.request.headers["Authorization"] == f"Bearer {SECRET}"
    # The undated hit has no year, so the since filter drops it before citation counts are looked up.
    assert json.loads(batch.calls.last.request.content) == {"ids": ["DOI:10.1234/old", "DOI:10.1234/new"]}


def test_service_rejects_empty_keywords_before_searching():
    with plugin_scope() as scope:
        scope.load(EXAMPLE)
        with pytest.raises(ValueError, match="Pass at least one keyword"):
            _service().search("example_catalog", "  ", since=None, sort="relevance", limit=10)


# The example plugin and the testing helper


def test_example_search_runs_offline_and_uses_its_optional_key():
    with plugin_scope() as scope:
        scope.load(EXAMPLE)
        assert plugins.registration("search source", "example_catalog").env == ("EXAMPLE_CATALOG_API_KEY",)
        assert rate.SERVICES["search_example_catalog"] == ({"catalog.example.org"}, 1.0)
        run = run_search("example_catalog", "graph networks", http={API: HITS}, since=2024,
                         env={"EXAMPLE_CATALOG_API_KEY": SECRET})
        anonymous = run_search("example_catalog", "graph networks", http={API: HITS}, max_results=1)
        with pytest.raises(SourceError, match="^example_catalog: HTTP 429$"):
            run_search("example_catalog", "x", http={API: 429})
        with pytest.raises(SourceError, match="^Example Catalog: quota exceeded$"):
            run_search("example_catalog", "x", http={API: {"error": "quota exceeded"}})
        http = MockHTTP({})
        with pytest.raises(UnexpectedRequest, match="No canned response for GET https://catalog.example.org"):
            run_search("example_catalog", "x", http=http)
        assert len(http.requests) == 1
    # run_search returns the source's hits as they are: the service filters by year afterwards.
    assert [record.title for record in run.records] == ["Older paper", "Newer paper", "Undated paper"]
    newer = run.records[1]
    assert (newer.source, newer.source_id, newer.paper_date, newer.venue, newer.doi, newer.abstract) == (
        "example_catalog", "2", date(2026, 2, 3), "J. Ex.", "10.1234/new", "An abstract.")
    assert run.records[0].authors == ("A. Old",) and run.records[2].arxiv_id == "2401.00001"
    assert run.records[0].url == "https://catalog.example.org/record/1"
    assert run.requests[0].url.params["from_year"] == "2024"
    assert run.requests[0].headers["Authorization"] == f"Bearer {SECRET}"
    assert "Authorization" not in anonymous.requests[0].headers and "from_year" not in anonymous.requests[0].url.params
    assert [record.title for record in anonymous.records] == ["Older paper"]
    assert "example_catalog" not in search_sources.registered_sources()
    assert "search_example_catalog" not in rate.SERVICES


def test_run_search_names_a_source_that_is_not_registered():
    with pytest.raises(ValueError, match="No search source 'missing' is registered"):
        run_search("missing", "x")


# Command line and check


def _install_example():
    directory = shared_paths().plugins
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy(EXAMPLE, directory / "example_search.py")
    return directory / "example_search.py"


def test_cli_lists_and_searches_a_plugin_source(capsys):
    _install_example()
    with pytest.raises(SystemExit):
        main(["paper", "search", "--help"])
    assert "One of the registered sources: arxiv, openreview, s2, pubmed, example_catalog" in " ".join(
        capsys.readouterr().out.split())
    with respx.mock:
        respx.get(API).respond(json=HITS)
        respx.post(f"{s2.GRAPH}/paper/batch").respond(json=[None, None, None])
        assert main(["paper", "search", "example_catalog", "graph networks", "--sort", "date", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [item["title"] for item in data["results"]] == ["Newer paper", "Older paper", "Undated paper"]
    assert data["results"][0]["ids"]["doi"] == "10.1234/new"


def test_cli_rejects_an_unknown_source_and_lists_the_registered_ones(capsys):
    with pytest.raises(SystemExit):
        main(["paper", "search", "bogus", "x"])
    assert "invalid choice: 'bogus' (choose from 'arxiv', 'openreview', 's2', 'pubmed')" in capsys.readouterr().err


def test_check_lists_search_sources_and_warns_about_their_unset_keys(capsys):
    path = _install_example()
    from paperglean.sources import registry

    assert registry.load_plugins() == []
    assert check.report_plugins({}) is True
    output = capsys.readouterr().out
    assert f"PASS Plugin {path} — registered search source example_catalog" in output
    assert (f"WARN Plugin {path} — EXAMPLE_CATALOG_API_KEY is not set "
            "(search source example_catalog declares it)") in output
    check.report_plugins({"EXAMPLE_CATALOG_API_KEY": SECRET})
    output = capsys.readouterr().out
    assert "WARN" not in output and SECRET not in output


def test_paper_server_check_lists_search_sources(tmp_path, monkeypatch, capsys):
    home = tmp_path / "server"
    (home / "plugins").mkdir(parents=True)
    (home / "plugins" / "catalog.py").write_text(EXAMPLE.read_text())
    (home / ".env").write_text(f"EXAMPLE_CATALOG_API_KEY={SECRET}\n")

    class Broken:
        async def call_tool(self, name, arguments):
            raise RuntimeError("offline")

    import paperglean.papers.mcp_server as mcp_server

    monkeypatch.setattr(mcp_server, "build_server", lambda service: Broken())
    assert standalone._check(home, SimpleNamespace(ref="arxiv:1706.03762")) == 1
    output = capsys.readouterr().out
    report = json.loads(output)
    assert report["search_sources"] == [*BUILTINS, "example_catalog"]
    assert report["plugins"][0]["registered"] == ["search source example_catalog"]
    assert report["keys"]["EXAMPLE_CATALOG_API_KEY"] is True and SECRET not in output
