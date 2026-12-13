"""`paperglean.testing` runs plugins offline and leaves no registrations behind."""

import subprocess
import sys
import textwrap
from datetime import date

import httpx
import pytest

from paperglean.models import DecisionType
from paperglean.papers import fetchers, plugins, rate
from paperglean.paths import RESOURCES
from paperglean.plugin import Document, ExtractionError, TransientPDFError
from paperglean.sources import registry
from paperglean.testing import MockHTTP, UnexpectedRequest, plugin_scope, run_fetcher, run_venue, source_record

EXAMPLES = RESOURCES / "plugins"
TODAY = date(2026, 11, 27)
FEED = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>Example</title>
<item><title>Feed paper</title><link>https://journal.example.org/a/1</link>
<description>An abstract from the feed.</description><pubDate>Mon, 02 Nov 2026 00:00:00 GMT</pubDate></item>
<item><title>Older paper</title><link>https://journal.example.org/a/0</link>
<description>Older.</description><pubDate>Mon, 03 Mar 2025 00:00:00 GMT</pubDate></item>
<item><title>No summary</title><link>https://journal.example.org/a/2</link>
<pubDate>Mon, 02 Nov 2026 00:00:00 GMT</pubDate></item>
</channel></rss>"""
PDF = b"%PDF-1.4\n% offline test\n%%EOF\n"


def test_example_journal_runs_offline_with_options_since_and_counters(source_clock):
    with plugin_scope() as scope:
        scope.load(EXAMPLES / "example_journal.py")
        run = run_venue("example_journal", http={"https://journal.example.org/rss.xml": FEED}, today=TODAY)
        recent = run_venue("example_journal", http={"https://journal.example.org/rss.xml": FEED},
                           since=date(2026, 1, 1), today=TODAY)
        custom = run_venue("example_journal", http={"https://feeds.example.net/ej.xml": FEED}, limit=1,
                           options={"feed_url": "https://feeds.example.net/ej.xml"}, today=TODAY)
        with pytest.raises(ValueError, match="feed_url must be an https"):
            run_venue("example_journal", options={"feed_url": "http://insecure"})
    assert [record.title for record in run.records] == ["Feed paper", "Older paper"]
    assert run.stats == {"skipped_no_abstract": 1}
    first = run.records[0]
    assert (first.source, first.venue, first.bucket, first.paper_date) == (
        "example_journal", "Example Journal", "journal", date(2026, 11, 2))
    assert [record.title for record in recent.records] == ["Feed paper"]
    assert [str(request.url) for request in custom.requests] == ["https://feeds.example.net/ej.xml"]
    assert len(custom.records) == 1 and custom.options == {"feed_url": "https://feeds.example.net/ej.xml"}
    assert source_clock.waits == []
    assert registry.get("example_journal") is None and "venue_example_journal" not in rate.SERVICES


def test_example_fetcher_uses_its_declared_key_and_classifies_failures():
    api = "https://library.example.org/api/v1/works"
    paper = source_record(doi="10.1234/example")
    with plugin_scope() as scope:
        scope.load(EXAMPLES / "example_fetcher.py")
        assert plugins.registration("fetcher", "example_library_pdf").env == ("EXAMPLE_LIBRARY_API_KEY",)
        http = MockHTTP({api: {"pdf_url": "https://library.example.org/files/1.pdf"},
                         "https://library.example.org/files/1.pdf": PDF})
        run = run_fetcher("example_library_pdf", paper, http=http, env={"EXAMPLE_LIBRARY_API_KEY": "fake-key"})
        assert run.result == PDF
        assert [str(request.url) for request in run.requests] == [
            f"{api}?doi=10.1234%2Fexample", "https://library.example.org/files/1.pdf"]
        assert run.requests[0].headers["Authorization"] == "Bearer fake-key"

        no_key = run_fetcher("example_library_pdf", paper)
        assert no_key.result is None and no_key.requests == []
        with pytest.raises(ExtractionError, match="no DOI"):
            run_fetcher("example_library_pdf", source_record(), env={"EXAMPLE_LIBRARY_API_KEY": "k"})
        with pytest.raises(ExtractionError, match="HTTP 404"):
            run_fetcher("example_library_pdf", paper, http={api: 404}, env={"EXAMPLE_LIBRARY_API_KEY": "k"})
        with pytest.raises(TransientPDFError, match="HTTP 429"):
            run_fetcher("example_library_pdf", paper, http={api: 429}, env={"EXAMPLE_LIBRARY_API_KEY": "k"})
        with pytest.raises(ExtractionError, match="PDF signature"):
            run_fetcher("example_library_pdf", paper, env={"EXAMPLE_LIBRARY_API_KEY": "k"}, http={
                api: {"pdf_url": "https://library.example.org/files/1.pdf"},
                "https://library.example.org/files/1.pdf": httpx.Response(200, content=b"<html>login</html>"),
            })
    assert "example_library_pdf" not in fetchers.registered_fetchers()
    assert plugins.registration("fetcher", "example_library_pdf") is None


def test_builtin_fetcher_runs_offline():
    record = source_record(raw={"venue_pdf": "https://venue.example/paper.pdf"})
    run = run_fetcher("venue_pdf", record, http={"https://venue.example/paper.pdf": PDF})
    assert run.result == PDF
    with pytest.raises(ExtractionError, match="no venue PDF URL"):
        run_fetcher("venue_pdf", source_record())


CONFERENCE = '''
from datetime import date
from paperglean.plugin import Record, conference

@conference("testconf", name="TestConf", route="ml", hosts={"conf.example": 1.0}, env=("CONF_TOKEN",))
class TestConf:
    def editions(self, ctx):
        return ctx.client.get("https://conf.example/years").json()

    def fetch(self, ctx):
        ctx.count("pages")
        response = ctx.client.get(f"https://conf.example/{ctx.year}", headers={"X-Token": ctx.env["CONF_TOKEN"]})
        for item in response.json():
            yield Record(title=item["title"], abstract="A.", url=item["url"], paper_date=date(ctx.year, 5, 1),
                         decision_raw=item["decision"])
'''


def test_conference_editions_year_overrides_and_handler(tmp_path):
    path = tmp_path / "testconf.py"
    path.write_text(textwrap.dedent(CONFERENCE))
    papers = {2026: [{"title": "Talk", "url": "https://conf.example/1", "decision": "Talk"},
                     {"title": "Poster", "url": "https://conf.example/2", "decision": "Poster"}],
              2025: [{"title": "Old talk", "url": "https://conf.example/3", "decision": "Talk"}]}

    def handler(request):
        if request.url.path == "/years":
            return [2026, 2025]
        return papers[int(request.url.path.strip("/"))]

    with plugin_scope() as scope:
        scope.load(path)
        newest = run_venue("testconf", http=handler, env={"CONF_TOKEN": "t"}, decision_overrides={"Talk": "oral"},
                           today=TODAY)
        older = run_venue("testconf", http=handler, env={"CONF_TOKEN": "t"}, year=2025, today=TODAY)
        with pytest.raises(ValueError, match="outside the supported editions"):
            run_venue("testconf", http=handler, env={"CONF_TOKEN": "t"}, year=2019, today=TODAY)
    assert (newest.year, newest.editions, newest.stats) == (2026, [2026, 2025], {"pages": 1})
    assert [(record.title, record.decision_type, record.venue_year) for record in newest.records] == [
        ("Talk", DecisionType.ORAL, 2026), ("Poster", DecisionType.UNTIERED, 2026)]
    assert [record.title for record in older.records] == ["Old talk"]
    assert newest.requests[1].headers["X-Token"] == "t"


def test_unmatched_requests_fail_loudly_and_methods_and_queries_match():
    http = MockHTTP({"POST https://api.example/search": {"ok": True}, "https://api.example/item": "text"})
    with http.client() as client:
        assert client.post("https://api.example/search").json() == {"ok": True}
        assert client.get("https://api.example/item?id=3").text == "text"
        with pytest.raises(UnexpectedRequest, match="GET https://api.example/search"):
            client.get("https://api.example/search")
        with pytest.raises(UnexpectedRequest, match="No canned response for GET https://other.example/"):
            client.get("https://other.example/")
    assert [request.method for request in http.requests] == ["POST", "GET", "GET", "GET"]


def test_scope_loads_modules_again_and_removes_them(tmp_path, monkeypatch):
    (tmp_path / "scoped_plugin.py").write_text(textwrap.dedent('''
        from paperglean.plugin import fetcher

        @fetcher("scoped_pdf")
        def scoped(ctx):
            return None
    '''))
    monkeypatch.syspath_prepend(str(tmp_path))
    for _ in range(2):
        with plugin_scope() as scope:
            scope.load("scoped_plugin")
            assert plugins.registration("fetcher", "scoped_pdf").origin == "module scoped_plugin"
        assert "scoped_pdf" not in fetchers.registered_fetchers() and "scoped_plugin" not in sys.modules


def test_scope_raises_plugin_errors_and_restores_state(tmp_path):
    broken = tmp_path / "broken.py"
    broken.write_text("from paperglean.plugin import fetcher\nfetcher('half_pdf')(lambda ctx: None)\n1 / 0\n")
    before = registry.venues(), fetchers.registered_fetchers(), dict(rate.SERVICES)
    with plugin_scope() as scope:
        with pytest.raises(ZeroDivisionError):
            scope.load(broken)
        assert "half_pdf" not in fetchers.registered_fetchers()
        scope.load(EXAMPLES / "example_journal.py")
    assert (registry.venues(), fetchers.registered_fetchers(), dict(rate.SERVICES)) == before


def test_testing_module_imports_without_pytest_or_respx():
    script = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in {'pytest', 'respx', '_pytest'}:\n"
        "            raise ImportError(name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import paperglean.testing\n"
        "print(sorted(paperglean.testing.__all__)[0])\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "FetcherRun"


def test_documents_are_returned_unchanged():
    with plugin_scope():
        fetchers.register_fetcher("text_only", lambda ctx: Document("text_only", "# Text"))
        assert run_fetcher("text_only", source_record()).result == Document("text_only", "# Text")
    assert "text_only" not in fetchers.registered_fetchers()
