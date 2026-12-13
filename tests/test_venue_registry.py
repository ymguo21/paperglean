import json
import textwrap
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import requests
import respx
import yaml

from paperglean import check, cli
from paperglean.config import ConfigError, load_settings
from paperglean.models import Bucket, DecisionType, SourceRecord
from paperglean.papers import rate
from paperglean.paths import REPO_ROOT, RESOURCES, shared_paths, user_paths
from paperglean.plugin import Record, conference, crossref_journal, journal, openreview_venue, pmlr_venue, register
from paperglean.profile import load_profile
from paperglean.sources import crossref, openreview, pmlr, registry
from paperglean.sources.ingest import ingest, ingest_list
from paperglean.sources.registry import IngestContext, VenueSpec
from paperglean.store.db import Database

FIXTURES = Path(__file__).parent / "fixtures" / "sources"
TODAY = date(2026, 11, 22)
PUBMED_JOURNALS = ["natmeth", "natbiotech", "natgenet", "genomebiol", "cellsyst", "natcomm"]
BUILTINS = ["arxiv", "biorxiv", "iclr", "icml", "neurips", "colt", "jmlr", "natmi", *PUBMED_JOURNALS]


class Embeddings:
    def embed(self, texts):
        return np.tile([1.0, 0.0], (len(texts), 1))


def _settings(**changes):
    settings = load_settings()
    return replace(settings, embedding=replace(settings.embedding, dimensions=2), **changes)


def _user_settings(text: str) -> None:
    user_paths().user_settings.write_text(textwrap.dedent(text))


def _no_editions(ctx):
    return [2026]


def _spec(id, name=None, bucket=Bucket.JOURNAL, **changes):
    fetch = changes.pop("fetch", lambda ctx: iter(()))
    return VenueSpec(id=id, name=name or id.upper(), bucket=bucket, fetch=fetch, **{"route": "ml", **changes})


# Registry


def test_builtins_keep_their_order_and_new_venues_follow_in_registration_order():
    assert [spec.id for spec in registry.venues()] == BUILTINS
    registry.register(_spec("zeta"))
    registry.register(_spec("alpha", bucket=Bucket.CONFERENCE, editions=_no_editions))
    assert [spec.id for spec in registry.venues()] == [*BUILTINS, "zeta", "alpha"]
    assert [spec.id for spec in registry.conferences()] == ["iclr", "icml", "neurips", "colt", "alpha"]
    assert [spec.id for spec in registry.journals()] == ["jmlr", "natmi", *PUBMED_JOURNALS, "zeta"]
    assert registry.id_for(Bucket.JOURNAL, "ZETA") == "zeta"
    assert registry.id_for(Bucket.ARXIV, None) == "arxiv"
    registry.unregister("iclr")
    registry.register(_spec("iclr", "ICLR", Bucket.CONFERENCE, editions=_no_editions))
    assert [spec.id for spec in registry.venues()][:4] == ["arxiv", "biorxiv", "iclr", "icml"]


@pytest.mark.parametrize(("spec", "message"), [
    (_spec("Bad"), "Invalid venue id"),
    (_spec("has-hyphen"), "Invalid venue id"),
    (_spec("1st"), "Invalid venue id"),
    (_spec("published", bucket=Bucket.FEED), "'published' is reserved"),
    (_spec("jmlr", "Other"), "already registered"),
    (_spec("jmlr2", "JMLR"), "already used by jmlr"),
    (_spec("conf", bucket=Bucket.CONFERENCE), "needs an editions function"),
    (_spec("feed", "arXiv", bucket=Bucket.FEED), "already used by arxiv"),
    (_spec("nofetch", fetch=None), "needs a fetch function"),
    (_spec("slow", hosts={"slow.example": 0}), "positive interval"),
])
def test_registry_rejects_invalid_venues(spec, message):
    with pytest.raises(ValueError, match=message):
        registry.register(spec)
    assert [spec.id for spec in registry.venues()] == BUILTINS


def test_conference_name_may_repeat_a_journal_name():
    registry.register(_spec("jmlr_conf", "JMLR", Bucket.CONFERENCE, editions=_no_editions))
    assert registry.id_for(Bucket.CONFERENCE, "JMLR") == "jmlr_conf"
    assert registry.id_for(Bucket.JOURNAL, "JMLR") == "jmlr"


# Pacing


def test_register_service_paces_a_plugin_host(source_clock):
    registry.register(_spec("paced", hosts={"plugin.example": 2.0, "api2.openreview.net": 1.0}))
    assert rate.SERVICES["venue_paced"] == ({"plugin.example"}, 2.0)
    assert "venue_paced" not in {rate._SERVICE_BY_HOST["api2.openreview.net"]}
    with respx.mock as router, rate.source_client() as client:
        router.get("https://plugin.example/a").respond(200)
        client.get("https://plugin.example/a")
        client.get("https://plugin.example/a")
    assert source_clock.waits == [2.0]
    assert (shared_paths().directory / "venue_paced.lock").exists()

    rate.register_service("venue_paced", ["plugin.example"], 2.0)
    with pytest.raises(ValueError, match="already registered"):
        rate.register_service("venue_paced", ["plugin.example"], 3.0)
    with pytest.raises(ValueError, match="already paced by service journals"):
        rate.register_service("mine", ["api.crossref.org"], 1.0)
    with pytest.raises(ValueError, match="positive"):
        rate.register_service("mine", ["other.example"], 0)


# Source families


def _openreview_notes(monkeypatch, venue_id, notes):
    calls = []

    def get(session, url, **kwargs):
        params = kwargs["params"]
        calls.append(params["content.venueid"])
        page = notes if params["content.venueid"] == venue_id else []
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({"notes": page[params["offset"]:][:params["limit"]]}).encode()
        return response

    monkeypatch.setattr(requests.Session, "get", get)
    monkeypatch.setattr(openreview, "cached_token", lambda: "offline-example")
    return calls


def _note(note_id, label, venue_id):
    return {
        "id": note_id, "pdate": 1747038179405,
        "content": {"title": {"value": f"Paper {note_id}"}, "abstract": {"value": "An abstract."},
                    "authors": {"value": ["A. Author"]}, "venue": {"value": label},
                    "venueid": {"value": venue_id}},
    }


def test_openreview_factory_uses_its_venue_id_template_and_overrides(monkeypatch, tmp_path):
    register(openreview_venue("colm", "COLM", venue_id="colmweb.org/{year}/Conference"))
    _user_settings("""
        decision_overrides:
          colm-2025: {"COLM 2025 Featured": spotlight}
    """)
    venue_id = "colmweb.org/2025/Conference"
    calls = _openreview_notes(monkeypatch, venue_id, [
        _note("a", "COLM 2025 Featured", venue_id), _note("b", "COLM 2025", venue_id),
        _note("c", "COLM 2025 Oral", venue_id),
    ])
    settings = _settings()
    assert registry.get("colm").origin.endswith("test_venue_registry.py")
    with Database(tmp_path / "db.sqlite") as db:
        stats = ingest(db, settings, Embeddings(), "colm", today=TODAY)
        assert stats["decision_types"] == {"spotlight": 1, "poster": 1, "oral": 1}
        assert db.find_paper_by_title("Paper a").venue == "COLM"
        assert db.find_paper_by_title("Paper a").venue_year == 2025
        assert ingest_list(db)[0]["id"] == "colm-2025"
    assert calls[:3] == ["colmweb.org/2027/Conference", "colmweb.org/2026/Conference", venue_id]


@respx.mock
def test_pmlr_family_matches_its_volume_titles_and_applies_overrides(tmp_path):
    respx.get(pmlr.CATALOG_URL).respond(text=textwrap.dedent("""
        <ul>
          <li><a href="v300"><b>Volume 300</b></a> Proceedings of COLT 2026</li>
          <li><a href="v258"><b>Volume 258</b></a> Proceedings of The 28th International Conference on
              Artificial Intelligence and Statistics, AISTATS 2025</li>
          <li><a href="v238"><b>Volume 238</b></a> Artificial Intelligence and Statistics 2024</li>
        </ul>
    """))
    listing = respx.get(f"{pmlr.CATALOG_URL}v258/assets/bib/citeproc.yaml").respond(
        text=(FIXTURES / "pmlr-citeproc.yaml").read_text()
    )
    register(pmlr_venue("aistats", "AISTATS", "AISTATS|Artificial Intelligence and Statistics"))
    assert registry.get("aistats").origin == __file__
    _user_settings("decision_overrides:\n  aistats-2025: {'*': oral}\n")
    settings = _settings()
    with Database(tmp_path / "db.sqlite") as db:
        with pytest.raises(ValueError, match="AISTATS ingest supports 2021–2025"):
            ingest(db, settings, Embeddings(), "aistats", today=TODAY, year=2020)
        stats = ingest(db, settings, Embeddings(), "aistats", today=TODAY)
        paper = db.find_paper_by_title(
            "Optimistic Q-learning for average reward and episodic reinforcement learning extended abstract"
        )
    assert listing.called and stats["added"] == 1 and stats["decision_types"] == {"oral": 1}
    assert (paper.venue, paper.venue_year, paper.decision_type) == ("AISTATS", 2025, DecisionType.ORAL)


CROSSREF_ITEMS = [
    {"DOI": "10.1/new", "type": "journal-article", "title": ["A  new\nresult"],
     "abstract": "<jats:title>Abstract</jats:title><jats:p>We prove &amp; test <jats:italic>x</jats:italic>.</jats:p>",
     "author": [{"given": "Ada", "family": "Lovelace"}, {"name": "The Consortium"}],
     "published-online": {"date-parts": [[2026, 10, 5]]}, "URL": "https://doi.org/10.1/new",
     "link": [{"URL": "https://journal.example/new.pdf", "content-type": "application/pdf"}]},
    {"DOI": "10.1/noabs", "type": "journal-article", "title": ["No abstract"],
     "published": {"date-parts": [[2026, 9, 1]]}},
    {"DOI": "10.1/second", "type": "journal-article", "title": ["Second"], "abstract": "<p>Plain.</p>",
     "issued": {"date-parts": [[2026, 8]]}},
    {"DOI": "10.1/old", "type": "journal-article", "title": ["Old"], "abstract": "Old abstract",
     "published": {"date-parts": [[2020, 1, 1]]}},
]


def test_strip_jats():
    assert crossref.strip_jats(CROSSREF_ITEMS[0]["abstract"]) == "We prove & test x ."
    assert crossref.strip_jats(None) == ""


@respx.mock
def test_crossref_journal_skips_missing_abstracts_and_filters_by_date(tmp_path):
    route = respx.get("https://api.crossref.org/journals/1076-9757/works").respond(
        json={"message": {"items": CROSSREF_ITEMS, "total-results": 4}},
    )
    register(crossref_journal("jair", "JAIR", "1076-9757", route="ml", types=["journal-article", "proceedings-article"]))
    settings = _settings()
    with Database(tmp_path / "db.sqlite") as db:
        stats = ingest(db, settings, Embeddings(), "jair", today=TODAY, since=date(2026, 1, 1))
        new = db.find_paper_by_title("A new result")
        assert db.find_paper_by_title("Old") is None
        assert db.find_paper_by_title("No abstract") is None
        assert db.find_paper_by_title("Second").paper_date == date(2026, 8, 1)
    assert (stats["added"], stats["skipped_no_abstract"]) == (2, 1)
    assert (new.venue, new.bucket, new.doi, new.pdf_url) == ("JAIR", Bucket.JOURNAL, "10.1/new",
                                                             "https://journal.example/new.pdf")
    assert new.abstract == "We prove & test x ." and new.authors == ("Ada Lovelace", "The Consortium")
    params = route.calls[0].request.url.params
    assert params["filter"] == "type:journal-article,type:proceedings-article,from-pub-date:2026-01-01"
    assert (params["sort"], params["order"]) == ("published", "desc")

    with Database(tmp_path / "limited.sqlite") as db:
        stats = ingest(db, settings, Embeddings(), "jair", today=TODAY, since=date(2026, 1, 1), limit=1)
    assert stats["added"] == 1 and "skipped_no_abstract" not in stats


def test_crossref_factory_validates_parameters():
    with pytest.raises(ValueError, match="issn"):
        crossref_journal("x", "X", "12345", route="ml")
    with pytest.raises(ValueError, match="types"):
        crossref_journal("x", "X", "1234-5678", route="ml", types="journal-article")


# Settings


def test_factories_validate_their_parameters():
    with pytest.raises(ValueError, match=r"\{year\}"):
        openreview_venue("colm", "COLM", venue_id="colm/2025")
    with pytest.raises(ValueError, match="regular expression"):
        pmlr_venue("aistats", "AISTATS", "(")
    with pytest.raises(ValueError, match="already used by iclr"):
        register(openreview_venue("colm", "ICLR"))


def test_old_journals_block_points_to_the_migration_script():
    _user_settings("journals:\n  backfill_years: 1\n")
    with pytest.raises(ConfigError, match=r"old `journals:` block.*oneoff/migrate_settings\.py"):
        load_settings()


@pytest.mark.parametrize(("text", "message"), [
    ("sources: {nope: {}}\n", r"Invalid venue id in sources: 'nope'"),
    ("sources: {jmlr: {extra: 1}}\n", r"sources\.jmlr: jmlr accepts no options"),
    ("sources: {natmi: {issn: '2522-5839'}}\n", r"sources\.natmi: unknown options issn"),
    ("sources: {natmi: {article_types: Article}}\n", r"article_types must be a list"),
    ("ingest: {editions: 5}\n", r"ingest contains unknown parameters: editions"),
])
def test_invalid_sources_and_ingest_settings(text, message):
    _user_settings(text)
    with pytest.raises(ConfigError, match=message):
        load_settings()


def test_decision_overrides_and_quotas_accept_registered_ids_only(tmp_path):
    _user_settings("decision_overrides:\n  myconf-2026: {Oral: oral}\n")
    with pytest.raises(ConfigError, match="Invalid venue id in decision_overrides"):
        load_settings()
    raw = yaml.safe_load((Path(__file__).parent / "fixtures/profile_with_seeds.yaml").read_text())
    raw["quotas"]["explore"] = {"myjournal": 1}
    profile = tmp_path / "profile.yaml"
    profile.write_text(yaml.safe_dump(raw))
    gate = load_settings(shared_only=True).gate
    with pytest.raises(ConfigError, match=r"Invalid venue ID in quotas\.explore\.myjournal: 'myjournal'"):
        load_profile(profile, gate)

    registry.register(_spec("myconf", "MyConf", Bucket.CONFERENCE, editions=_no_editions, origin="x.py"))
    registry.register(_spec("myjournal", "MyJournal", origin="x.py"))
    assert load_settings().decision_overrides == {"myconf-2026": {"Oral": DecisionType.ORAL}}
    assert load_profile(profile, gate).quotas["explore"] == {"myjournal": 1}


# Plugins


GOOD_PLUGIN = '''
from datetime import date
from paperglean.plugin import Record, journal

@journal("goodj", name="Good Journal", route="ml", hosts={"good.example": 1.5})
def fetch(ctx):
    for item in ctx.client.get("https://good.example/list.json").json():
        yield Record(title=item["title"], abstract=item["abstract"], url=item["url"],
                     paper_date=date.fromisoformat(item["date"]), authors=item["authors"])
'''

GOOD_ITEMS = [
    {"title": "Plugin paper one", "abstract": "First.", "url": "https://good.example/1", "date": "2026-11-01",
     "authors": ["A. Writer"]},
    {"title": "Plugin paper two", "abstract": "Second.", "url": "https://good.example/2", "date": "2026-10-01",
     "authors": []},
    {"title": "Plugin paper old", "abstract": "Old.", "url": "https://good.example/3", "date": "2020-01-01",
     "authors": []},
]


def _plugins(**files):
    directory = shared_paths().plugins
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (directory / f"{name}.py").write_text(textwrap.dedent(text))
    return directory


@respx.mock
def test_plugin_journal_registers_paces_and_ingests(tmp_path, source_clock):
    respx.get("https://good.example/list.json").respond(json=GOOD_ITEMS)
    directory = _plugins(good=GOOD_PLUGIN, _private="raise RuntimeError('never imported')")
    assert registry.load_plugins(directory) == []
    assert registry.load_plugins(directory) == []
    spec = registry.get("goodj")
    assert spec.origin == str(directory / "good.py") and spec.bucket == Bucket.JOURNAL
    assert rate.SERVICES["venue_goodj"] == ({"good.example"}, 1.5)
    with Database(tmp_path / "db.sqlite") as db:
        stats = ingest(db, _settings(), Embeddings(), "goodj", today=TODAY, since=date(2026, 1, 1))
        paper = db.find_paper_by_title("Plugin paper one")
        assert db.find_paper_by_title("Plugin paper old") is None
        assert ingest_list(db) == [{"id": "goodj", "papers": 2,
                                    "last_ingested_at": db.last_successful_run("ingest:goodj")["finished_at"]}]
    assert stats["added"] == 2 and stats["embedded"] == 2
    assert (paper.venue, paper.authors, paper.url) == ("Good Journal", ("A. Writer",), "https://good.example/1")


@respx.mock
def test_plugin_conference_editions_and_generic_overrides(tmp_path):
    @conference("plugconf", name="PlugConf", route="ml", hosts={"plug.example": 1.0})
    class PlugConf:
        def editions(self, ctx):
            return [2026, 2025]

        def fetch(self, ctx):
            yield Record(title=f"Talk {ctx.year}", abstract="A.", url="https://plug.example/1",
                         paper_date=date(ctx.year, 6, 1), decision_raw="Long talk")
            yield Record(title=f"Poster {ctx.year}", abstract="B.", url="https://plug.example/2",
                         paper_date=date(ctx.year, 6, 1), decision_raw="Poster", decision_type="poster")

    assert registry.get("plugconf").origin == __file__
    _user_settings("decision_overrides:\n  plugconf-2025: {Long talk: oral}\n")
    with Database(tmp_path / "db.sqlite") as db:
        stats = ingest(db, _settings(), Embeddings(), "plugconf", today=TODAY, year=2025)
        talk = db.find_paper_by_title("Talk 2025")
        default = ingest(db, _settings(), Embeddings(), "plugconf", today=TODAY)
    assert stats["decision_types"] == {"oral": 1, "poster": 1}
    assert (talk.venue, talk.venue_year, talk.decision_type) == ("PlugConf", 2025, DecisionType.ORAL)
    assert default["decision_types"] == {"untiered": 1, "poster": 1}


def test_plugin_fetch_errors_name_the_venue_and_file(tmp_path):
    directory = _plugins(failing='''
        from paperglean.plugin import journal

        @journal("failing", name="Failing", route="ml")
        def fetch(ctx):
            yield from ()
            raise KeyError("missing field")
    ''')
    registry.load_plugins(directory)
    with Database(tmp_path / "db.sqlite") as db:
        with pytest.raises(RuntimeError, match=r"Venue failing \(plugin .*failing\.py\) failed: KeyError"):
            ingest(db, _settings(), Embeddings(), "failing", today=TODAY)
        run = db.conn.execute("SELECT job, status, error FROM runs").fetchone()
    assert (run["job"], run["status"]) == ("ingest:failing", "failed")
    assert "failing.py" in run["error"]


def test_broken_plugin_is_reported_by_check_while_others_work(monkeypatch, capsys):
    directory = _plugins(a_broken="raise RuntimeError('boom')\n", good=GOOD_PLUGIN)
    errors = registry.load_plugins(directory)
    assert [(error.path.name, error.message) for error in errors] == [("a_broken.py", "RuntimeError: boom")]
    assert registry.get("goodj") is not None and registry.get("iclr") is not None

    for key in ("LLM_API_KEY", "LLM_MODEL", "EMBED_API_KEY"):
        monkeypatch.setenv(key, "offline")
    for probe in ("_llm", "_embedding", "_openreview"):
        monkeypatch.setattr(check, probe, lambda *_: "Reachable")
    monkeypatch.setattr(check, "create_embedding_client", lambda _: object())
    monkeypatch.setattr(check, "prepare_seeds", lambda *_: {})
    monkeypatch.setattr(check, "schedule_action", lambda *_, **__: {"registered": True, "daily_at": "09:00",
                                                                    "timezone": "UTC"})
    paths = user_paths()
    raw = yaml.safe_load((Path(__file__).parent / "fixtures/profile_with_seeds.yaml").read_text())
    raw["quotas"]["explore"] = {"goodj": 1}
    paths.profile.write_text(yaml.safe_dump(raw))
    with Database(":memory:") as db:
        assert not check.run_check(db, load_settings(), paths, REPO_ROOT)
    output = capsys.readouterr().out
    assert f"FAIL Plugin {directory / 'a_broken.py'} — RuntimeError: boom" in output
    assert f"PASS Plugin {directory / 'good.py'} — registered venue goodj (journal)" in output
    assert "WARN Venue goodj — No imported papers. Run `paperglean ingest goodj`." in output


def test_unknown_ids_in_settings_mention_failed_plugins():
    registry.load_plugins(_plugins(broken="raise ImportError('no module named foo')\n"))
    _user_settings("sources:\n  myjournal: {}\n")
    with pytest.raises(ConfigError, match=r"plugins failed to load: broken\.py: ImportError"):
        load_settings()


EXAMPLE_FEED = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>Example</title>
<item><title>Feed paper</title><link>https://journal.example.org/a/1</link>
<description>An abstract from the feed.</description><pubDate>Mon, 02 Nov 2026 00:00:00 GMT</pubDate></item>
<item><title>No summary</title><link>https://journal.example.org/a/2</link>
<pubDate>Mon, 02 Nov 2026 00:00:00 GMT</pubDate></item>
</channel></rss>"""


@respx.mock
def test_example_plugin_loads_and_yields_records(tmp_path):
    respx.get("https://journal.example.org/rss.xml").respond(text=EXAMPLE_FEED)
    assert registry.load_plugins(Path(str(RESOURCES / "plugins"))) == []
    assert rate.SERVICES["venue_example_journal"] == ({"journal.example.org"}, 1.0)
    with Database(tmp_path / "db.sqlite") as db:
        preview = ingest(db, _settings(), None, "example_journal", today=TODAY, dry_run=True)
    assert preview["records"] == [{
        "title": "Feed paper", "date": "2026-11-02", "url": "https://journal.example.org/a/1", "pdf_url": None,
        "decision_raw": None, "decision_type": None,
    }]
    assert preview["skipped_no_abstract"] == 1
    _user_settings("sources:\n  example_journal: {feed_url: 'http://insecure'}\n")
    with pytest.raises(ConfigError, match="feed_url must be an https"):
        load_settings()


# CLI


@respx.mock
def test_cli_dry_run_loads_plugins_and_writes_nothing(capsys):
    respx.get("https://good.example/list.json").respond(json=GOOD_ITEMS)
    _plugins(good=GOOD_PLUGIN)
    assert cli.main(["ingest", "goodj", "--dry-run", "--since", "2026-01-01"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["id"] == "goodj" and output["fetched"] == 2
    assert [record["title"] for record in output["records"]] == ["Plugin paper one", "Plugin paper two"]
    assert output["decision_types"] == {"unclassified": 2}
    with Database(user_paths().db) as db:
        assert db.conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 0
        assert db.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0


@respx.mock
def test_dry_run_defaults_to_five_records_and_applies_overrides(tmp_path):
    items = [{"title": f"Paper {index}", "abstract": "A.", "url": f"https://good.example/{index}",
              "date": "2026-11-01", "authors": []} for index in range(8)]
    respx.get("https://good.example/list.json").respond(json=items)
    registry.load_plugins(_plugins(good=GOOD_PLUGIN))
    with Database(tmp_path / "db.sqlite") as db:
        preview = ingest(db, _settings(), None, "goodj", today=TODAY, dry_run=True)
        assert db.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0
    assert preview["fetched"] == 5 and preview["since"] == "2023-11-22"


@pytest.mark.parametrize(("argv", "message"), [
    (["ingest", "nope"], "Unknown venue 'nope'; choose one of "),
    (["ingest", "iclr", "--since", "2026-01-01"], "ICLR is a conference: choose an edition with --year, not --since"),
    (["ingest", "jmlr", "--year", "2025"], "JMLR is a journal: start from a date with --since, not --year"),
])
def test_cli_rejects_unknown_ids_with_the_registered_list(capsys, argv, message):
    assert cli.main(argv) == 1
    assert message in capsys.readouterr().err


def test_check_reports_invalid_settings_and_plugin_errors(capsys):
    _plugins(broken="raise RuntimeError('boom')\n")
    _user_settings("sources:\n  colm: {}\n")
    assert cli.main(["check"]) == 1
    output = capsys.readouterr().out
    assert "FAIL Plugin" in output and "broken.py — RuntimeError: boom" in output
    assert "FAIL Settings — Invalid venue id in sources: 'colm'" in output


def test_ingest_context_client_is_paced_and_closed():
    ctx = IngestContext(venue=registry.get("jmlr"), today=TODAY)
    client = ctx.client
    assert ctx.client is client and not client.is_closed
    ctx.count("skipped")
    ctx.count("skipped", 2)
    assert ctx.stats == {"skipped": 3}
    ctx.close()
    assert client.is_closed


def test_source_record_from_plugin_keeps_its_fields_but_takes_the_venue():
    @journal("passthrough", name="Passthrough", route="ml")
    def fetch(ctx):
        yield SourceRecord(title="T", abstract="A", authors=(), paper_date=date(2026, 1, 1), bucket=Bucket.CONFERENCE,
                           url="https://x.example", source="custom", source_id="c1", venue="Other")

    spec = registry.get("passthrough")
    record, = spec.fetch(IngestContext(venue=spec, today=TODAY))
    assert (record.source, record.source_id, record.venue, record.bucket) == ("custom", "c1", "Passthrough",
                                                                               Bucket.JOURNAL)


def test_record_requires_title_url_and_date():
    spec = registry.get("jmlr")
    with pytest.raises(ValueError, match="valid title, paper_date"):
        Record(title=" ", abstract="", url="https://x", paper_date="2026").to_source_record(
            spec, IngestContext(venue=spec, today=TODAY))
