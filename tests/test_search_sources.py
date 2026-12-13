"""Registered search sources: built-ins, plugins, the CLI, check, paper-server and the testing helper."""

import json
import shutil
import textwrap
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import respx

import yaml

from paperglean import check
from paperglean.cli import main
from paperglean.config import ConfigError, load_settings
from paperglean.papers import host, plugins, rate, s2, search_sources, standalone
from paperglean.papers.config import PaperSettings
from paperglean.papers.errors import SourceError
from paperglean.papers.search_sources import SearchContext, register_source, unregister_source
from paperglean.papers.service import PaperService
from paperglean.paths import RESOURCES, shared_paths, user_paths
from paperglean.plugin import search_source
from paperglean.testing import MockHTTP, UnexpectedRequest, plugin_scope, run_search

EXAMPLE = RESOURCES / "plugins" / "example_search.py"
API = "https://catalog.example.org/api/v1/search"
BUILTINS = ("arxiv", "openreview", "s2", "openalex", "pubmed")
DEFAULTS = ("s2", "arxiv", "openreview", "openalex", "pubmed")
SECRET = "fake-catalog-key-123"
HITS = {"results": [
    {"id": 1, "title": "Older paper", "published": "2023-05-01", "doi": "10.1234/old", "authors": ["A. Old"]},
    {"id": 2, "title": "Newer paper", "published": "2026-02-03", "doi": "10.1234/new", "journal": "J. Ex.",
     "abstract": "An abstract.", "url": "https://catalog.example.org/record/2"},
    {"id": 3, "title": "", "published": "2026-01-01"},
    {"id": 4, "title": "Undated paper", "arxiv": "2401.00001"},
]}


def _service(env=None, sources=DEFAULTS) -> PaperService:
    settings = PaperSettings(env=env or {}, search_sources=sources)
    return PaperService(lambda refs: settings)


def _user_settings(text: str) -> None:
    user_paths().user_settings.write_text(textwrap.dedent(text))


# Registry


def test_builtin_sources_are_registered_in_order_with_their_descriptions():
    assert search_sources.registered_sources()[:5] == BUILTINS
    assert [source.description for source in search_sources.enabled_sources(DEFAULTS)] == [
        "Semantic Scholar (broad)", "arXiv (preprints)", "OpenReview (conference submissions, including under review)",
        "OpenAlex (broad, all fields)", "PubMed (biomedicine)",
    ]
    for name in BUILTINS:
        registration = plugins.registration("search source", name)
        assert registration.origin == plugins.BUILTIN
        assert registration.env == (("NCBI_API_KEY",) if name == "pubmed" else ())


def test_unknown_and_disabled_sources_are_refused_with_how_to_enable_them():
    with pytest.raises(ValueError, match="^Unknown source bogus; use one of s2, arxiv, openreview, openalex, pubmed$"):
        _service().search("bogus", "x", since=None, sort="relevance", limit=10)
    with pytest.raises(ValueError, match="^Search source pubmed is not enabled"):
        _service(sources=("s2", "arxiv")).search("pubmed", "x", since=None, sort="relevance", limit=10)
    with pytest.raises(ValueError, match=r"^Search source openalex is not enabled; add it to search\.sources in "
                                         r"settings\.yaml to use it \(enabled: s2, arxiv\)$"):
        _service(sources=("s2", "arxiv")).search("openalex", "x", since=None, sort="relevance", limit=10)
    with plugin_scope() as scope:
        scope.load(EXAMPLE)
        with pytest.raises(ValueError, match="Search source example_catalog is not enabled"):
            _service().search("example_catalog", "x", since=None, sort="relevance", limit=10)


def test_validate_sources_checks_a_nonempty_list_of_unique_registered_names():
    assert search_sources.validate_sources(["openalex", "s2"]) == ("openalex", "s2")
    for value, message in (
        ([], "must be a nonempty list of search source names"), ("s2", "must be a nonempty list"),
        (["s2", "s2"], "lists search source 's2' more than once"), (["s2", ""], "nonempty strings"),
        (["medline"], "Unknown search source 'medline'; registered sources: arxiv, openreview, s2, openalex, pubmed"),
    ):
        with pytest.raises(ValueError, match=message):
            search_sources.validate_sources(value)


# Settings


def test_search_sources_setting_defaults_validates_and_reads_the_ncbi_key():
    shared_paths().env_file.write_text("NCBI_API_KEY=ncbi-key\nS2_API_KEY=fake\n")
    settings = load_settings()
    assert settings.search_sources == DEFAULTS
    assert settings.env["NCBI_API_KEY"] == "ncbi-key" and settings.env["S2_API_KEY"] == "fake"
    _user_settings("search:\n  sources: [openalex, arxiv]\n")
    assert load_settings().search_sources == ("openalex", "arxiv")
    _user_settings("search:\n  sources: [medline]\n")
    with pytest.raises(ConfigError, match=r"^search\.sources: Unknown search source 'medline'; registered sources: "):
        load_settings()
    _user_settings("search:\n  sources: []\n")
    with pytest.raises(ConfigError, match="search.sources: must be a nonempty list of search source names"):
        load_settings()
    _user_settings("search:\n  default: s2\n")
    with pytest.raises(ConfigError, match="search contains unknown parameters: default"):
        load_settings()


def test_search_sources_setting_names_plugins_that_failed_to_load():
    directory = shared_paths().plugins
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "broken.py").write_text("raise RuntimeError('no luck')\n")
    from paperglean.sources import registry

    registry.load_plugins()
    _user_settings("search:\n  sources: [s2, mine]\n")
    with pytest.raises(ConfigError, match=r"Unknown search source 'mine'.*plugins failed to load: broken\.py"):
        load_settings()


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
        listing = _service({"EXAMPLE_CATALOG_API_KEY": SECRET}, ("example_catalog",)).search(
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
            _service(sources=("example_catalog",)).search("example_catalog", "  ", since=None, sort="relevance",
                                                          limit=10)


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


def test_cli_searches_a_plugin_source_once_settings_enable_it(capsys):
    _install_example()
    with pytest.raises(SystemExit):
        main(["paper", "search", "--help"])
    assert "A source listed in search.sources in settings.yaml" in " ".join(capsys.readouterr().out.split())
    assert main(["paper", "search", "example_catalog", "graph networks"]) == 1
    assert capsys.readouterr().err.strip() == (
        "paperglean: Search source example_catalog is not enabled; add it to search.sources in settings.yaml to use "
        "it (enabled: s2, arxiv, openreview, openalex, pubmed)")
    _user_settings("search:\n  sources: [s2, example_catalog]\n")
    with respx.mock:
        respx.get(API).respond(json=HITS)
        respx.post(f"{s2.GRAPH}/paper/batch").respond(json=[None, None, None])
        assert main(["paper", "search", "example_catalog", "graph networks", "--sort", "date", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [item["title"] for item in data["results"]] == ["Newer paper", "Older paper", "Undated paper"]
    assert data["results"][0]["ids"]["doi"] == "10.1234/new"


def test_cli_rejects_an_unknown_source_and_lists_the_enabled_ones(capsys):
    assert main(["paper", "search", "bogus", "x"]) == 1
    assert capsys.readouterr().err.strip() == "paperglean: Unknown source bogus; use one of s2, arxiv, openreview, openalex, pubmed"


def test_check_reports_the_configured_search_sources(monkeypatch, capsys):
    for key in ("LLM_API_KEY", "LLM_MODEL", "EMBED_API_KEY"):
        monkeypatch.setenv(key, "offline")
    for probe in ("_llm", "_embedding", "_openreview"):
        monkeypatch.setattr(check, probe, lambda *_: "Reachable")
    monkeypatch.setattr(check, "create_embedding_client", lambda _: object())
    monkeypatch.setattr(check, "prepare_seeds", lambda *_: {})
    monkeypatch.setattr(check, "schedule_action", lambda *_, **__: {"registered": True, "daily_at": "09:00",
                                                                    "timezone": "UTC"})
    raw = yaml.safe_load((Path(__file__).parent / "fixtures/profile_with_seeds.yaml").read_text())
    user_paths().profile.write_text(yaml.safe_dump(raw))
    _user_settings("search:\n  sources: [openalex, arxiv]\n")
    main(["check"])
    assert "PASS Search sources — openalex, arxiv (default openalex)" in capsys.readouterr().out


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


def test_paper_server_check_lists_the_configured_search_sources(tmp_path, monkeypatch, capsys):
    home = tmp_path / "server"
    (home / "plugins").mkdir(parents=True)
    (home / "plugins" / "catalog.py").write_text(EXAMPLE.read_text())
    (home / ".env").write_text(f"EXAMPLE_CATALOG_API_KEY={SECRET}\nPAPER_SEARCH_SOURCES=example_catalog, arxiv\n")

    class Broken:
        async def call_tool(self, name, arguments):
            raise RuntimeError("offline")

    import paperglean.papers.mcp_server as mcp_server

    built = []
    monkeypatch.setattr(mcp_server, "build_server", lambda service, **options: built.append(options) or Broken())
    assert standalone._check(home, SimpleNamespace(ref="arxiv:1706.03762", route="ml")) == 1
    output = capsys.readouterr().out
    report = json.loads(output)
    assert report["search_sources"] == ["example_catalog", "arxiv"]
    assert built[0]["settings"].search_sources == ("example_catalog", "arxiv")
    assert report["plugins"][0]["registered"] == ["search source example_catalog"]
    assert report["keys"]["EXAMPLE_CATALOG_API_KEY"] is True and SECRET not in output
    assert report["keys"]["NCBI_API_KEY"] is False


def test_paper_server_defaults_and_rejects_unknown_search_sources(tmp_path, monkeypatch, capsys):
    home = tmp_path / "server"
    home.mkdir()
    assert standalone.search_sources(home) == DEFAULTS
    (home / ".env").write_text("PAPER_SEARCH_SOURCES=s2,medline\n")
    with pytest.raises(ValueError, match="^PAPER_SEARCH_SOURCES: Unknown search source 'medline'"):
        standalone.search_sources(home)
    monkeypatch.setenv("PAPER_SERVER_HOME", str(home))
    monkeypatch.setattr(host, "_host", host._host)  # main() configures paper-server as the host; restore it after
    assert standalone.main(["check"]) == 2
    assert "paper-server: PAPER_SEARCH_SOURCES: Unknown search source 'medline'" in capsys.readouterr().err
