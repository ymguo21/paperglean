"""MCP server behaviour with a fake paper service: no network, no real downloads."""

import json
import os
import time

import anyio
import pytest

pytest.importorskip("mcp")

from paperglean.models import Bucket, SourceRecord
from paperglean.papers.mcp_server import FetchCache, build_server
from paperglean.papers.service import Listing

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


class FakeService:
    def __init__(self, text: str = "abcdefghij" * 10):
        self.text = text
        self.fetches: list[str] = []
        self.searches: list[tuple] = []

    def fetch(self, ref, out):
        self.fetches.append(f"{ref.kind}:{ref.value}")
        (out / "figures").mkdir(parents=True, exist_ok=True)
        (out / "paper.md").write_text(self.text, encoding="utf-8")
        (out / "meta.json").write_text(json.dumps({
            "title": "A Paper", "ids": {"arxiv": ref.value}, "text_source": "arxiv_html",
            "figure_source": "arxiv_pdf", "failures": {},
        }), encoding="utf-8")
        (out / "figures" / "index.json").write_text(json.dumps([
            {"figure": "Figure 1", "page": 3, "caption": "The method.", "file": "figures/page-3.png"},
        ]), encoding="utf-8")
        (out / "figures" / "page-3.png").write_bytes(PNG)
        return out, {}

    def search(self, source, keywords, *, since, sort, limit):
        self.searches.append((source, keywords, since, sort, limit))
        return Listing([SourceRecord(
            source="arxiv", source_id="2212.07677", title="A Paper", abstract="An abstract.", authors=("A. Author",),
            paper_date=None, bucket=Bucket.ARXIV, url="https://arxiv.org/abs/2212.07677",
        )], ["note"])


def call(server, name, arguments):
    return anyio.run(server.call_tool, name, arguments)


def texts(result):
    return [block.text for block in result.content if block.type == "text"]


@pytest.fixture
def setup(tmp_path):
    service = FakeService()
    return service, build_server(cache_root=tmp_path, service=service)


def test_tools_are_listed_read_only():
    server = build_server(service=FakeService())
    tools = {tool.name: tool for tool in anyio.run(server.list_tools)}
    assert set(tools) == {"search", "show", "citations", "references", "similar", "fetch"}
    assert all(tool.annotations.read_only_hint for tool in tools.values())
    assert "pages" in tools["fetch"].input_schema["properties"]


def test_fetch_pages_text_and_reuses_the_cached_copy(setup):
    service, server = setup
    first = texts(call(server, "fetch", {"ref": "arxiv:2212.07677", "max_chars": 40}))
    summary = json.loads(first[0])
    assert first[1] == service.text[:40]
    assert (summary["offset"], summary["next_offset"], summary["total_chars"]) == (0, 40, 100)
    assert summary["figures"] == [{"figure": "Figure 1", "page": 3, "caption": "The method."}]
    assert summary["cached"] is False

    last = texts(call(server, "fetch", {"ref": "arxiv:2212.07677", "offset": 80, "max_chars": 40}))
    summary = json.loads(last[0])
    assert last[1] == service.text[80:]
    assert summary["next_offset"] is None and summary["cached"] is True
    assert "figures" not in summary
    assert service.fetches == ["arxiv:2212.07677"]


def test_fetch_pages_returns_cached_figure_images_and_names_missing_pages(setup):
    service, server = setup
    result = call(server, "fetch", {"ref": "arxiv:2212.07677", "pages": [3, 9]})
    images = [block for block in result.content if block.type == "image"]
    summary = json.loads(texts(result)[0])
    assert len(images) == 1 and images[0].mime_type == "image/png"
    assert (summary["pages"], summary["missing_pages"], summary["available_pages"]) == ([3], [9], [3])
    assert service.fetches == ["arxiv:2212.07677"]


def test_refresh_and_stale_cache_download_again(setup, tmp_path):
    service, server = setup
    call(server, "fetch", {"ref": "arxiv:2212.07677"})
    call(server, "fetch", {"ref": "arxiv:2212.07677", "refresh": True})
    assert len(service.fetches) == 2

    directory = FetchCache(service, tmp_path).directory("arxiv:2212.07677")
    old = time.time() - 8 * 86_400
    os.utime(directory / "meta.json", (old, old))
    call(server, "fetch", {"ref": "arxiv:2212.07677"})
    assert len(service.fetches) == 3


def test_fetch_via_keeps_its_own_cached_copy(tmp_path):
    class ViaService(FakeService):
        def __init__(self):
            super().__init__()
            self.vias = []

        def fetch(self, ref, out, via=None):
            self.vias.append(via)
            return super().fetch(ref, out)

    service = ViaService()
    server = build_server(cache_root=tmp_path, service=service)
    call(server, "fetch", {"ref": "arxiv:2212.07677"})
    call(server, "fetch", {"ref": "arxiv:2212.07677", "via": ["openalex_pdf", "s2_pdf"]})
    call(server, "fetch", {"ref": "arxiv:2212.07677", "via": ["openalex_pdf", "s2_pdf"], "offset": 10})
    assert service.vias == [None, ["openalex_pdf", "s2_pdf"]]
    cache = FetchCache(service, tmp_path)
    assert cache.directory("arxiv:2212.07677") != cache.directory("arxiv:2212.07677", ("openalex_pdf", "s2_pdf"))

    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match=r"(?s)via.0.*Input should be 'arxiv_html'"):
        call(server, "fetch", {"ref": "arxiv:2212.07677", "via": ["nope"]})
    assert len(service.vias) == 2 and len(list(tmp_path.glob("arxiv-*/"))) == 2


def test_distinct_refs_get_distinct_cache_directories(tmp_path):
    cache = FetchCache(FakeService(), tmp_path)
    assert cache.directory("arxiv:2212.07677") != cache.directory("doi:10.1/x")
    assert cache.directory("arxiv:2212.07677") == cache.directory("https://arxiv.org/abs/2212.07677")


@pytest.mark.parametrize("arguments, message", [
    ({"ref": "arxiv:2212.07677", "pages": [1, 2, 3, 4, 5]}, "at most 4 pages"),
    ({"ref": "arxiv:2212.07677", "offset": -1}, "offset"),
    ({"ref": "arxiv:2212.07677", "max_chars": 0}, "max_chars"),
    ({"ref": "not a ref"}, "Accepted"),
])
def test_bad_fetch_arguments_reach_the_client_as_tool_errors(setup, arguments, message):
    _, server = setup
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match=message):
        call(server, "fetch", arguments)


def test_search_returns_records_and_notices(setup):
    service, server = setup
    result = call(server, "search", {"query": "in-context learning", "source": "arxiv", "since": 2022})
    data = json.loads(texts(result)[0])
    assert data["notices"] == ["note"]
    assert data["results"][0]["title"] == "A Paper"
    assert service.searches == [("arxiv", "in-context learning", 2022, "relevance", 10)]


def test_search_limit_is_bounded(setup):
    _, server = setup
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="limit"):
        call(server, "search", {"query": "x", "limit": 101})


SEARCH_SCHEMA = {
    "query": {"title": "Query", "type": "string"},
    "source": {"default": "s2", "enum": ["s2", "arxiv", "openreview", "openalex"], "title": "Source", "type": "string"},
    "since": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None, "title": "Since"},
    "sort": {"default": "relevance", "enum": ["relevance", "date", "citations"], "title": "Sort", "type": "string"},
    "limit": {"default": 10, "title": "Limit", "type": "integer"},
}
SOURCES = ("s2 = Semantic Scholar (broad); arxiv = arXiv (preprints); openreview = OpenReview (conference "
           "submissions, including under review); openalex = OpenAlex (broad, all fields)")
FETCHERS = ["arxiv_html", "arxiv_pdf", "venue_pdf", "openreview_pdf", "openalex_pdf", "s2_pdf"]


def _tool(server, name):
    return next(tool for tool in anyio.run(server.list_tools) if tool.name == name)


def test_default_settings_offer_the_default_sources_and_describe_the_default_chain(setup):
    _, server = setup
    search, fetch = _tool(server, "search"), _tool(server, "fetch")
    properties = {name: dict(entry) for name, entry in search.input_schema["properties"].items()}
    assert all(entry.pop("description") for entry in properties.values())  # every parameter explains itself
    assert properties == SEARCH_SCHEMA and search.input_schema["required"] == ["query"]
    assert f"- search: keyword search in one source per call. Sources: {SOURCES}. The default is s2." \
        in server.instructions
    assert ("It tries, in order: arXiv HTML, arXiv PDF, the venue's PDF, OpenReview PDF, open-access PDF found by "
            "OpenAlex, open-access PDF found by Semantic Scholar.") in server.instructions
    assert "or a card reference YYYY-MM-DD/N. Prefer an identifier" in server.instructions  # PaperGlean has cards
    assert f"Sources: {SOURCES}." in search.description
    assert fetch.description.startswith(
        "Read a paper's full text as Markdown, in parts. Sources are tried in this order until one has the paper: "
        "arXiv HTML (arxiv_html), arXiv PDF (arxiv_pdf), the venue's PDF (venue_pdf), OpenReview PDF "
        "(openreview_pdf), open-access PDF found by OpenAlex (openalex_pdf), open-access PDF found by Semantic "
        "Scholar (s2_pdf).\n")
    for tool in anyio.run(server.list_tools):
        assert "\n " not in tool.description, tool.name  # no indentation left over from a docstring
        assert all(entry.get("description") for entry in tool.input_schema["properties"].values()), tool.name
    via = fetch.input_schema["properties"]["via"]
    assert via["anyOf"][0] == {"items": {"enum": FETCHERS, "type": "string"}, "type": "array"} and via["default"] is None
    assert set(fetch.input_schema["properties"]) == {"ref", "offset", "max_chars", "pages", "refresh", "via"}


def test_configured_sources_and_chain_shape_the_tools_including_plugins(tmp_path):
    from mcp.server.mcpserver.exceptions import ToolError

    from paperglean.papers.config import PaperSettings
    from paperglean.paths import RESOURCES
    from paperglean.testing import plugin_scope

    service = FakeService()
    with plugin_scope() as scope:
        scope.load(RESOURCES / "plugins" / "example_search.py")
        scope.load(RESOURCES / "plugins" / "example_fetcher.py")
        settings = PaperSettings(search_sources=("example_catalog", "arxiv"),
                                 fetch_order=("example_library_pdf", "arxiv_pdf"))
        server = build_server(cache_root=tmp_path, service=service, settings=settings)
        search, fetch = _tool(server, "search"), _tool(server, "fetch")
    source = search.input_schema["properties"]["source"]
    assert source["enum"] == ["example_catalog", "arxiv"] and source["default"] == "example_catalog"
    sources = "example_catalog = Example Catalog (a library catalogue); arxiv = arXiv (preprints)"
    assert f"Sources: {sources}. The default is example_catalog." in server.instructions
    assert f"Sources: {sources}." in search.description
    assert "It tries, in order: the example library's PDF, arXiv PDF.\n" in server.instructions
    assert "Semantic Scholar (broad)" not in server.instructions and "OpenAlex (broad" not in server.instructions
    assert fetch.description.startswith(
        "Read a paper's full text as Markdown, in parts. Sources are tried in this order until one has the paper: "
        "the example library's PDF (example_library_pdf), arXiv PDF (arxiv_pdf).\n")
    assert fetch.input_schema["properties"]["via"]["anyOf"][0]["items"]["enum"] == [*FETCHERS, "example_library_pdf"]

    call(server, "search", {"query": "graph networks"})
    call(server, "search", {"query": "graph networks", "source": "arxiv"})
    assert service.searches == [("example_catalog", "graph networks", None, "relevance", 10),
                                ("arxiv", "graph networks", None, "relevance", 10)]
    with pytest.raises(ToolError, match="source"):
        call(server, "search", {"query": "x", "source": "s2"})
