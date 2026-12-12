"""MCP server behaviour with a fake paper service: no network, no real downloads."""

import json
import os
import time

import anyio
import pytest

pytest.importorskip("mcp")

from paperglean.models import Bucket, SourceRecord
from paperglean.papers.mcp_server import RESULT_CHARS, FetchCache, build_server
from paperglean.papers.service import Listing

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32
FRONT = "# A Paper\n\nAda Author\n\n###### Abstract\n\nAn abstract.\n\n"
INTRO = "## 1 Introduction\n\nWhy it matters.\n\n"
DETAILS = "### 2.1 Details\n\nThe details.\n\n"
CONCLUSION = "## 3 Conclusion\n\nIt works.\n\n"
MAIN = "## 2 Method\n\nHow it works.\n\n" + DETAILS + CONCLUSION
REFERENCES = "## References\n\n- [1] A cited paper.\n\n"
APPENDIX = "## Appendix A Proofs\n\nThe proof.\n"
PAPER = FRONT + INTRO + MAIN + REFERENCES + APPENDIX


class FakeService:
    def __init__(self, text: str = PAPER):
        self.text = text
        self.fetches: list[str] = []
        self.searches: list[tuple] = []

    def fetch(self, ref, out, route):
        self.fetches.append(f"{ref.kind}:{ref.value}")
        self.routes = [*getattr(self, "routes", []), route]
        (out / "figures").mkdir(parents=True, exist_ok=True)
        (out / "paper.md").write_text(self.text, encoding="utf-8")
        (out / "meta.json").write_text(json.dumps({
            "title": "A Paper", "ids": {"arxiv": ref.value}, "venue": "ICLR", "decision": "ICLR 2026 Poster",
            "route": route, "text_source": "arxiv_html", "text_version": "preprint", "figure_source": "arxiv_pdf",
            "failures": {},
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


def test_fetch_without_sections_returns_summary_outline_front_and_introduction(setup):
    service, server = setup
    first = texts(call(server, "fetch", {"ref": "arxiv:2212.07677", "route": "ml"}))
    summary = json.loads(first[0])
    assert first[1] == FRONT + INTRO
    assert (summary["sections"], summary["next_sections"]) == (["front", "1"], ["2", "3"])
    assert (summary["status"], summary["decision"], summary["venue"]) == ("accepted", "ICLR 2026 Poster", "ICLR")
    assert summary["total_chars"] == len(PAPER) and summary["chars"] == len(FRONT + INTRO)
    assert summary["main_chars"] == len(FRONT + INTRO + MAIN)
    assert summary["outline"] == [
        f"front  Front matter (front, {len(FRONT)} chars)",
        f"1  Introduction (main, {len(INTRO)} chars)",
        f"2  Method (main, {len(MAIN) - len(CONCLUSION)} chars)",
        f"  2.1  Details (main, {len(DETAILS)} chars)",
        f"3  Conclusion (main, {len(CONCLUSION)} chars)",
        f"references  References (references, {len(REFERENCES)} chars)",
        f"A  Proofs (appendix, {len(APPENDIX)} chars)",
    ]
    assert summary["figures"] == [{"figure": "Figure 1", "page": 3, "caption": "The method."}]
    assert summary["cached"] is False


def test_fetch_sections_reads_the_cached_copy_by_outline_id(setup):
    service, server = setup
    call(server, "fetch", {"ref": "arxiv:2212.07677", "route": "ml"})

    def read(*ids):
        result = texts(call(server, "fetch", {"ref": "arxiv:2212.07677", "route": "ml", "sections": list(ids)}))
        return json.loads(result[0]), result[1]

    summary, text = read("main")
    assert text == FRONT + INTRO + MAIN and summary["next_sections"] is None  # no references or appendix
    assert summary["sections"] == ["front", "1", "2", "3"] and summary["cached"] is True
    assert summary["outline"][1] == f"1  Introduction (main, {len(INTRO)} chars)"  # main also starts a reading
    assert summary["status"] == "accepted" and summary["figures"]
    lean = read("2")[0]
    assert set(lean) == {"ref", "title", "cached", "sections", "next_sections", "chars"}
    assert set(read("main", "A")[0]) > {"outline", "status"}
    assert read("2.1")[1] == DETAILS
    assert read("2..3")[1] == MAIN
    assert read("1..A")[1] == INTRO + MAIN + "[…]\n\n" + APPENDIX  # ranges skip the reference list
    assert read("references")[1] == REFERENCES
    assert read("A", "1")[0]["sections"] == ["1", "A"]  # always in reading order
    assert service.fetches == ["arxiv:2212.07677"]


def test_fetch_results_stay_under_the_cap_and_name_what_is_left(tmp_path):
    titles = ["Introduction", *(f"Part {number}" for number in range(2, 9))]
    body = "".join(f"## {n} {t}\n\n" + ("Word " * 3_000 + "\n\n") * 2 for n, t in enumerate(titles, start=1))
    long = "## 9 Long proof\n\n" + ("Step " * 2_000 + "\n\n") * 12
    service = FakeService(FRONT + body + long + "## 10 Conclusion\n\nDone.\n")
    server = build_server(cache_root=tmp_path, service=service)

    def read(arguments):
        result = texts(call(server, "fetch", {"ref": "arxiv:2212.07677", "route": "ml", **arguments}))
        assert len(result[0]) + len(result[1]) <= RESULT_CHARS
        return json.loads(result[0]), result[1]

    summary, text = read({})
    assert summary["sections"] == ["front", "1"] and summary["next_sections"][:2] == ["2", "3"]
    assert summary["next_sections"][-1] == "10" and text.startswith(FRONT)
    summary, text = read({"sections": ["main"]})  # 30,000-character sections: only front and 1 fit with the outline
    assert summary["sections"] == ["front", "1"] and "outline" in summary and text.startswith(FRONT)
    pieces, request, seen = [], ["main"], []
    while request:
        summary, text = read({"sections": request})
        assert summary["sections"], "every result returns at least one section"
        seen += summary["sections"]
        pieces.append(text)
        request = summary["next_sections"]
    assert len(pieces) > 2 and "9#1" in seen and "9#2" in seen and seen[-1] == "10"
    assert "[9 continued, part 2 of" in "".join(pieces)
    assert "".join(pieces).replace("[…]\n\n", "").count("Step ") == 24_000


@pytest.mark.parametrize("arguments, message", [
    ({"sections": ["Z"]}, "No section 'Z'"),
    ({"sections": ["3..1"]}, "runs backwards"),
    ({"sections": ["2#5"]}, "2 has parts #1 to #1"),
    ({"sections": ["1"], "pages": [3]}, "sections or pages"),
])
def test_bad_section_requests_reach_the_client(setup, arguments, message):
    _, server = setup
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match=message):
        call(server, "fetch", {"ref": "arxiv:2212.07677", "route": "ml", **arguments})


def test_fetch_pages_returns_cached_figure_images_and_names_missing_pages(setup):
    service, server = setup
    result = call(server, "fetch", {"ref": "arxiv:2212.07677", "route": "ml", "pages": [3, 9]})
    images = [block for block in result.content if block.type == "image"]
    summary = json.loads(texts(result)[0])
    assert len(images) == 1 and images[0].mime_type == "image/png"
    assert (summary["pages"], summary["missing_pages"], summary["available_pages"]) == ([3], [9], [3])
    assert service.fetches == ["arxiv:2212.07677"]


def test_refresh_and_stale_cache_download_again(setup, tmp_path):
    service, server = setup
    call(server, "fetch", {"ref": "arxiv:2212.07677", "route": "ml"})
    call(server, "fetch", {"ref": "arxiv:2212.07677", "route": "ml", "refresh": True})
    assert len(service.fetches) == 2

    directory = FetchCache(service, tmp_path).directory("arxiv:2212.07677", "ml")
    old = time.time() - 8 * 86_400
    os.utime(directory / "meta.json", (old, old))
    call(server, "fetch", {"ref": "arxiv:2212.07677", "route": "ml"})
    assert len(service.fetches) == 3


def test_fetch_via_keeps_its_own_cached_copy(tmp_path):
    class ViaService(FakeService):
        def __init__(self):
            super().__init__()
            self.vias = []

        def fetch(self, ref, out, route, via=None):
            self.vias.append(via)
            return super().fetch(ref, out, route)

    service = ViaService()
    server = build_server(cache_root=tmp_path, service=service)
    call(server, "fetch", {"ref": "arxiv:2212.07677", "route": "ml"})
    call(server, "fetch", {"ref": "arxiv:2212.07677", "route": "ml", "via": ["openalex_pdf", "s2_pdf"]})
    call(server, "fetch", {"ref": "arxiv:2212.07677", "route": "ml", "via": ["openalex_pdf", "s2_pdf"], "sections": ["2"]})
    assert service.vias == [None, ["openalex_pdf", "s2_pdf"]]
    cache = FetchCache(service, tmp_path)
    assert cache.directory("arxiv:2212.07677", "ml") != cache.directory("arxiv:2212.07677", "ml", ("openalex_pdf", "s2_pdf"))

    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match=r"(?s)via.0.*Input should be 'arxiv_html'"):
        call(server, "fetch", {"ref": "arxiv:2212.07677", "route": "ml", "via": ["nope"]})
    assert len(service.vias) == 2 and len(list(tmp_path.glob("arxiv-*/"))) == 2


def test_distinct_refs_get_distinct_cache_directories(tmp_path):
    cache = FetchCache(FakeService(), tmp_path)
    assert cache.directory("arxiv:2212.07677", "ml") != cache.directory("doi:10.1/x", "ml")
    assert cache.directory("arxiv:2212.07677", "ml") == cache.directory("https://arxiv.org/abs/2212.07677", "ml")


@pytest.mark.parametrize("arguments, message", [
    ({"ref": "arxiv:2212.07677", "route": "ml", "pages": [1, 2, 3, 4, 5]}, "at most 4 pages"),
    ({"ref": "not a ref", "route": "ml"}, "Accepted"),
    ({"ref": "arxiv:2212.07677"}, "route"),
    ({"ref": "arxiv:2212.07677", "route": "bio"}, "route"),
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
    "source": {"default": "s2", "enum": ["s2", "arxiv", "openreview", "openalex", "pubmed"], "title": "Source", "type": "string"},
    "since": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None, "title": "Since"},
    "sort": {"default": "relevance", "enum": ["relevance", "date", "citations"], "title": "Sort", "type": "string"},
    "limit": {"default": 10, "title": "Limit", "type": "integer"},
}
SOURCES = ("s2 = Semantic Scholar (broad); arxiv = arXiv (preprints); openreview = OpenReview (conference "
           "submissions, including under review); openalex = OpenAlex (broad, all fields); pubmed = PubMed (biomedicine)")
FETCHERS = ["arxiv_html", "arxiv_pdf", "venue_pdf", "openreview_pdf", "openalex_pdf", "s2_pdf", "pmc", "biorxiv"]
ML_CHAIN = ("arXiv HTML, arXiv PDF, the venue's PDF, OpenReview PDF, open-access PDF found by OpenAlex, open-access "
            "PDF found by Semantic Scholar")
AI4BIO_CHAIN = ("PubMed Central (JATS XML, with its PDF for figure pages), the venue's PDF, bioRxiv full text from its "
                "requester-pays S3 bucket (needs AWS keys), arXiv HTML, arXiv PDF, open-access PDF found by OpenAlex, "
                "open-access PDF found by Semantic Scholar")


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
    assert ("Every call names a route, which sets the sources tried in order: ml for arXiv and OpenReview papers and "
            f"ML conferences and journals: {ML_CHAIN}; ai4bio for journal articles with a DOI, PubMed or PMC records, "
            f"and bioRxiv: {AI4BIO_CHAIN}.") in server.instructions
    assert "or a card reference YYYY-MM-DD/N. Prefer an identifier" in server.instructions  # PaperGlean has cards
    assert f"Sources: {SOURCES}." in search.description
    assert fetch.description.startswith(
        "Read a paper's full text as Markdown, section by section. route chooses the sources, tried in order until "
        "one has the paper: ml for arXiv and OpenReview papers and ML conferences and journals: arXiv HTML "
        "(arxiv_html), arXiv PDF (arxiv_pdf), the venue's PDF (venue_pdf), OpenReview PDF (openreview_pdf), "
        "open-access PDF found by OpenAlex (openalex_pdf), open-access PDF found by Semantic Scholar (s2_pdf); "
        "ai4bio for journal articles with a DOI, PubMed or PMC records, and bioRxiv: PubMed Central (JATS XML, with "
        "its PDF for figure pages) (pmc), ")
    for tool in anyio.run(server.list_tools):
        assert "\n " not in tool.description, tool.name  # no indentation left over from a docstring
        assert all(entry.get("description") for entry in tool.input_schema["properties"].values()), tool.name
    via = fetch.input_schema["properties"]["via"]
    assert via["anyOf"][0] == {"items": {"enum": FETCHERS, "type": "string"}, "type": "array"} and via["default"] is None
    assert set(fetch.input_schema["properties"]) == {"ref", "route", "sections", "pages", "refresh", "via"}
    assert fetch.input_schema["required"] == ["ref", "route"]
    route = fetch.input_schema["properties"]["route"]
    assert route["enum"] == ["ml", "ai4bio"] and "default" not in route
    assert route["description"] == (
        "The full-text route: ml for arXiv and OpenReview papers and ML conferences and journals; ai4bio for journal "
        "articles with a DOI, PubMed or PMC records, and bioRxiv.")
    assert "40,000 characters" in fetch.description and "max_chars" not in fetch.description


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
                                 fetch_routes={"ml": ("example_library_pdf", "arxiv_pdf"), "ai4bio": ("pmc",)})
        server = build_server(cache_root=tmp_path, service=service, settings=settings)
        search, fetch = _tool(server, "search"), _tool(server, "fetch")
    source = search.input_schema["properties"]["source"]
    assert source["enum"] == ["example_catalog", "arxiv"] and source["default"] == "example_catalog"
    sources = "example_catalog = Example Catalog (a library catalogue); arxiv = arXiv (preprints)"
    assert f"Sources: {sources}. The default is example_catalog." in server.instructions
    assert f"Sources: {sources}." in search.description
    assert ("ml for arXiv and OpenReview papers and ML conferences and journals: the example library's PDF, arXiv PDF; "
            "ai4bio for journal articles with a DOI, PubMed or PMC records, and bioRxiv: PubMed Central") in server.instructions
    assert "Semantic Scholar (broad)" not in server.instructions and "OpenAlex (broad" not in server.instructions
    assert ("ml for arXiv and OpenReview papers and ML conferences and journals: the example library's PDF "
            "(example_library_pdf), arXiv PDF (arxiv_pdf); ai4bio") in fetch.description
    assert fetch.input_schema["properties"]["via"]["anyOf"][0]["items"]["enum"] == [*FETCHERS, "example_library_pdf"]

    call(server, "search", {"query": "graph networks"})
    call(server, "search", {"query": "graph networks", "source": "arxiv"})
    assert service.searches == [("example_catalog", "graph networks", None, "relevance", 10),
                                ("arxiv", "graph networks", None, "relevance", 10)]
    with pytest.raises(ToolError, match="source"):
        call(server, "search", {"query": "x", "source": "s2"})
