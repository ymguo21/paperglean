"""Plugins from installed entry points, origin tracking, and plugin-declared credentials."""

import json
import textwrap
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import respx
import yaml

from paperglean import check, cli, web
from paperglean.config import ConfigError, load_settings
from paperglean.papers import config as paper_config
from paperglean.papers import fetchers, plugins, standalone
from paperglean.paths import shared_paths, user_paths
from paperglean.plugin import VenueSpec, register
from paperglean.sources import registry

SECRET = "fake-secret-value-123"


@dataclass
class FakeEntryPoint:
    name: str
    value: str
    group: str
    dist: SimpleNamespace | None = None

    def load(self):
        module, _, attribute = self.value.partition(":")
        imported = __import__(module, fromlist=["_"])
        return getattr(imported, attribute) if attribute else imported


@pytest.fixture
def installed(monkeypatch, tmp_path):
    """Write modules into a directory on sys.path and advertise them as entry points of fake distributions."""
    site = tmp_path / "site"
    site.mkdir()
    monkeypatch.syspath_prepend(str(site))
    advertised: list[FakeEntryPoint] = []

    def entry_points(*, group):
        return [entry for entry in advertised if entry.group == group]

    monkeypatch.setattr(plugins, "metadata", SimpleNamespace(entry_points=entry_points))
    modules = []

    def add(distribution: str, name: str, module: str, source: str, *, group=registry.ENTRY_POINT_GROUP,
            version="1.0", attribute=""):
        (site / f"{module}.py").write_text(textwrap.dedent(source))
        modules.append(module)
        value = f"{module}:{attribute}" if attribute else module
        advertised.append(FakeEntryPoint(name, value, group, SimpleNamespace(name=distribution, version=version)))

    yield add
    import sys

    for module in modules:
        sys.modules.pop(module, None)


def _files(**files):
    directory = shared_paths().plugins
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (directory / f"{name}.py").write_text(textwrap.dedent(text))
    return directory


VENUE = '''
from paperglean.plugin import journal

@journal("{id}", name="{name}", route="ml", env=({env}))
def fetch(ctx):
    yield from ()
'''

FETCHER = '''
from paperglean.plugin import fetcher

@fetcher("{name}", hosts={{"{host}": 1.0}}, env=("{env}",))
def fetch(ctx):
    return None
'''


def test_entry_points_load_after_files_in_distribution_order_with_their_origin(installed):
    installed("zeta-plugins", "zeta", "zeta_plugin", VENUE.format(id="zetaj", name="Zeta", env=""))
    installed("alpha_plugins", "alpha", "alpha_plugin", FETCHER.format(name="alpha_pdf", host="alpha.example",
                                                                       env="ALPHA_KEY"))
    directory = _files(local=VENUE.format(id="localj", name="Local", env=""))
    try:
        assert registry.load_plugins() == []
        origins = [plugin.origin for plugin in plugins.loaded_plugins()]
        assert origins == [str(directory / "local.py"), "alpha_plugins 1.0 (entry point alpha)",
                           "zeta-plugins 1.0 (entry point zeta)"]
        assert registry.get("zetaj").origin == "zeta-plugins 1.0 (entry point zeta)"
        assert plugins.registration("fetcher", "alpha_pdf") == plugins.Registration(
            "fetcher", "alpha_pdf", "alpha_plugins 1.0 (entry point alpha)", ("ALPHA_KEY",))
        assert "alpha_pdf" in fetchers.registered_fetchers()
        assert registry.load_plugins() == []  # loading again imports nothing
    finally:
        fetchers.unregister_fetcher("alpha_pdf")


def test_a_broken_entry_point_is_skipped_and_its_partial_registrations_undone(installed):
    installed("broken-dist", "broken", "broken_plugin", '''
        from paperglean.plugin import fetcher, journal

        @journal("halfj", name="Half", route="ml")
        def fetch(ctx):
            yield from ()

        @fetcher("half_pdf")
        def half(ctx):
            return None

        raise RuntimeError("boom")
    ''')
    installed("good-dist", "good", "good_plugin", VENUE.format(id="goodj", name="Good", env=""))
    errors = registry.load_plugins()
    assert [str(error) for error in errors] == ["broken-dist 1.0 (entry point broken): RuntimeError: boom"]
    assert errors[0].path is None and errors[0].source == "broken-dist 1.0 (entry point broken)"
    assert registry.get("halfj") is None and "half_pdf" not in fetchers.registered_fetchers()
    assert plugins.registration("venue", "halfj") is None
    assert registry.get("goodj") is not None
    assert "broken-dist 1.0 (entry point broken): RuntimeError: boom" in registry.plugin_hint()


def test_a_broken_plugin_file_keeps_nothing_it_registered():
    _files(half='''
        from paperglean.plugin import journal

        @journal("halfj", name="Half", route="ml")
        def fetch(ctx):
            yield from ()

        raise ImportError("no module named missing")
    ''')
    assert [error.message for error in registry.load_plugins()] == ["ImportError: no module named missing"]
    assert registry.get("halfj") is None


def test_duplicate_ids_name_the_plugin_that_registered_first(installed):
    directory = _files(first=VENUE.format(id="samej", name="Same", env=""))
    installed("dupe-dist", "dupe", "dupe_plugin", VENUE.format(id="samej", name="Other", env=""))
    installed("dupe-fetch", "fetch", "dupe_fetch", FETCHER.format(name="arxiv_pdf", host="x.example", env="X_KEY"))
    errors = {error.origin: error.message for error in registry.load_plugins()}
    assert errors["dupe-dist 1.0 (entry point dupe)"] == (
        f"ValueError: Venue id 'samej' is already registered (plugin {directory / 'first.py'})")
    assert errors["dupe-fetch 1.0 (entry point fetch)"] == (
        "ValueError: A fetcher named 'arxiv_pdf' is already registered (built-in)")


def test_entry_point_attribute_must_exist(installed):
    installed("attr-dist", "attr", "attr_plugin", "VALUE = 1\n", attribute="missing")
    installed("attr-ok", "ok", "attr_ok_plugin", "VALUE = 1\n", attribute="VALUE")
    errors = registry.load_plugins()
    assert [(error.origin, error.message.split(":")[0]) for error in errors] == [
        ("attr-dist 1.0 (entry point attr)", "AttributeError")]


def test_entry_point_discovery_errors_are_reported(monkeypatch):
    def entry_points(*, group):
        raise OSError("corrupt metadata")

    monkeypatch.setattr(plugins, "metadata", SimpleNamespace(entry_points=entry_points))
    assert [str(error) for error in registry.load_plugins()] == [
        "entry points paperglean.plugins: OSError: corrupt metadata"]


# Declared credentials


def test_declared_variables_reach_settings_env_from_dotenv_and_process(monkeypatch):
    _files(lib=FETCHER.format(name="lib_pdf", host="lib.example", env="LIB_API_KEY"),
           venue=VENUE.format(id="keyj", name="Keyed", env='"KEYJ_TOKEN", "LIB_API_KEY"'))
    env_file = shared_paths().env_file
    env_file.write_text(f"LIB_API_KEY={SECRET}\nKEYJ_TOKEN=from-file\nUNDECLARED_KEY=nope\n")
    monkeypatch.setenv("KEYJ_TOKEN", "from-process")
    try:
        assert registry.load_plugins() == []
        settings = load_settings(paths=user_paths())
        assert settings.env["LIB_API_KEY"] == SECRET
        assert settings.env["KEYJ_TOKEN"] == "from-process"
        assert "UNDECLARED_KEY" not in settings.env
        assert registry.get("keyj").env == ("KEYJ_TOKEN", "LIB_API_KEY")
        assert set(plugins.declared_env()) == {
            "LIB_API_KEY", "KEYJ_TOKEN", "NCBI_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
        }  # NCBI_API_KEY: PubMed; the AWS keys: the biorxiv fetcher
        assert [item.name for item in plugins.declared_env()["LIB_API_KEY"]] == ["lib_pdf", "keyj"]
    finally:
        fetchers.unregister_fetcher("lib_pdf")


@pytest.mark.parametrize("env", [("lower_case",), ("1ABC",), ("A-B",), (5,), b"KEY"])
def test_invalid_variable_names_are_rejected(env):
    with pytest.raises(ValueError, match="env"):
        fetchers.register_fetcher("bad_env_pdf", lambda ctx: None, env=env)
    with pytest.raises(ValueError, match="env"):
        register(VenueSpec(id="badenv", name="Bad env", bucket="journal", fetch=lambda ctx: iter(()), route="ml", env=env))
    assert "bad_env_pdf" not in fetchers.registered_fetchers() and registry.get("badenv") is None


def test_a_single_name_and_duplicates_are_accepted():
    spec = register(VenueSpec(id="onekey", name="One key", bucket="journal", fetch=lambda ctx: iter(()), route="ml",
                              env="ONE_KEY"))
    assert spec.env == ("ONE_KEY",)
    fetchers.register_fetcher("twice_pdf", lambda ctx: None, env=["A_KEY", "A_KEY"])
    try:
        assert plugins.registration("fetcher", "twice_pdf").env == ("A_KEY",)
    finally:
        fetchers.unregister_fetcher("twice_pdf")


def _offline_check(monkeypatch):
    for key in ("LLM_API_KEY", "LLM_MODEL", "EMBED_API_KEY"):
        monkeypatch.setenv(key, "offline")
    for probe in ("_llm", "_embedding", "_openreview"):
        monkeypatch.setattr(check, probe, lambda *_: "Reachable")
    monkeypatch.setattr(check, "create_embedding_client", lambda _: object())
    monkeypatch.setattr(check, "prepare_seeds", lambda *_: {})
    monkeypatch.setattr(check, "schedule_action", lambda *_, **__: {"registered": True, "daily_at": "09:00",
                                                                    "timezone": "UTC"})
    from pathlib import Path

    raw = yaml.safe_load((Path(__file__).parent / "fixtures/profile_with_seeds.yaml").read_text())
    user_paths().profile.write_text(yaml.safe_dump(raw))


def test_check_lists_plugins_and_warns_about_unset_variables_without_values(monkeypatch, capsys, installed):
    _offline_check(monkeypatch)
    directory = _files(lib=FETCHER.format(name="lib_pdf", host="lib.example", env="LIB_API_KEY"),
                       set_key=FETCHER.format(name="set_pdf", host="set.example", env="SET_API_KEY"))
    installed("paperglean-colm", "colm", "colm_plugin", '''
        from paperglean.plugin import openreview_venue, register

        register(openreview_venue("colm", "COLM", venue_id="colmweb.org/{year}/Conference"))
    ''', version="0.3.1")
    shared_paths().env_file.write_text(f"SET_API_KEY={SECRET}\n")
    try:
        assert cli.main(["check"]) == 0
    finally:
        fetchers.unregister_fetcher("lib_pdf")
        fetchers.unregister_fetcher("set_pdf")
    output = capsys.readouterr().out
    assert f"PASS Plugin {directory / 'lib.py'} — registered fetcher lib_pdf" in output
    assert "PASS Plugin paperglean-colm 0.3.1 (entry point colm) — registered venue colm (conference)" in output
    assert (f"WARN Plugin {directory / 'lib.py'} — LIB_API_KEY is not set (fetcher lib_pdf declares it); "
            f"add it to {shared_paths().env_file} or the environment") in output
    assert "SET_API_KEY is not set" not in output
    assert SECRET not in output


def test_check_without_plugins_says_so(monkeypatch, capsys):
    _offline_check(monkeypatch)
    assert cli.main(["check"]) == 0
    assert "PASS Plugins — none installed" in capsys.readouterr().out


@respx.mock
def test_cli_ingests_a_venue_from_an_installed_package(installed, capsys):
    installed("paperglean-feeds", "feeds", "feeds_plugin", '''
        from datetime import date
        from paperglean.plugin import Record, journal

        @journal("feedj", name="Feed Journal", route="ml", hosts={"feed.example": 1.0}, env=("FEED_KEY",))
        def fetch(ctx):
            items = ctx.client.get("https://feed.example/list", headers={"X-Key": ctx.env["FEED_KEY"]}).json()
            for item in items:
                yield Record(title=item, abstract="A.", url=f"https://feed.example/{item}",
                             paper_date=date(2026, 11, 1))
    ''')
    route = respx.get("https://feed.example/list").respond(json=["one", "two"])
    shared_paths().env_file.write_text(f"FEED_KEY={SECRET}\n")
    assert cli.main(["ingest", "feedj", "--dry-run", "--since", "2026-01-01"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["fetched"] == 2 and output["origin"] == "paperglean-feeds 1.0 (entry point feeds)"
    assert route.calls.last.request.headers["X-Key"] == SECRET


def test_web_server_loads_plugins_before_settings(monkeypatch):
    _files(good=VENUE.format(id="webj", name="Web Journal", env=""))
    user_paths().user_settings.write_text("sources:\n  webj: {}\n")
    with pytest.raises(ConfigError):
        load_settings(credentials=False)
    started = []

    class Server:
        def __init__(self, port, paths, gate):
            started.append(port)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def serve_until_idle(self):
            pass

    monkeypatch.setattr(web, "CardServer", Server)
    web.main()
    assert started and registry.get("webj") is not None


# paper-server


def test_paper_server_loads_its_own_entry_point_group_and_declared_keys(installed, tmp_path):
    installed("server-fetch", "lib", "server_fetch_plugin",
              FETCHER.format(name="server_lib_pdf", host="srv.example", env="SERVER_LIB_KEY"),
              group=standalone.ENTRY_POINT_GROUP)
    installed("paperglean-only", "other", "pg_only_plugin", FETCHER.format(name="pg_only_pdf", host="pg.example",
                                                                           env="PG_KEY"))
    home = tmp_path / "server"
    home.mkdir()
    (home / ".env").write_text(f"SERVER_LIB_KEY={SECRET}\nPAPER_FETCH_ORDER_ML=server_lib_pdf,s2_pdf\n")
    try:
        assert standalone.load_server_plugins(home) == []
        assert "pg_only_pdf" not in fetchers.registered_fetchers()
        env = paper_config.load_env(home / ".env")
        assert env["SERVER_LIB_KEY"] == SECRET
        assert standalone.fetch_routes(home)["ml"] == ("server_lib_pdf", "s2_pdf")
        assert standalone._settings(home).env["SERVER_LIB_KEY"] == SECRET
        assert standalone._plugin_report({}) == [{
            "origin": "server-fetch 1.0 (entry point lib)", "registered": ["fetcher server_lib_pdf"],
            "missing_env": ["SERVER_LIB_KEY"],
        }]
        assert standalone._plugin_report(env)[0]["missing_env"] == []
    finally:
        fetchers.unregister_fetcher("server_lib_pdf")


def test_paper_server_check_reports_plugins_and_key_presence_only(installed, tmp_path, monkeypatch, capsys):
    installed("server-fetch", "lib", "server_fetch_plugin2",
              FETCHER.format(name="server_lib2_pdf", host="srv2.example", env="SERVER_LIB_KEY"),
              group=standalone.ENTRY_POINT_GROUP)
    home = tmp_path / "server"
    home.mkdir()
    (home / ".env").write_text(f"SERVER_LIB_KEY={SECRET}\n")

    class Broken:
        async def call_tool(self, name, arguments):
            raise RuntimeError("offline")

    import paperglean.papers.mcp_server as mcp_server

    monkeypatch.setattr(mcp_server, "build_server", lambda service, **_: Broken())
    try:
        standalone.load_server_plugins(home)
        assert standalone._check(home, SimpleNamespace(ref="arxiv:1706.03762", route="ml")) == 1
    finally:
        fetchers.unregister_fetcher("server_lib2_pdf")
    output = capsys.readouterr().out
    report = json.loads(output)
    assert report["keys"]["SERVER_LIB_KEY"] is True
    assert report["plugins"][0]["registered"] == ["fetcher server_lib2_pdf"]
    assert SECRET not in output
