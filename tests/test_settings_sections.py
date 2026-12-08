import ast
import dataclasses
from pathlib import Path

import pytest
import yaml

from paperglean import check
from paperglean.config import SECTION_MODULES, ConfigError, Settings, load_sections, load_settings
from paperglean.papers.config import DEFAULT_FETCH_ORDER
from paperglean.paths import REPO_ROOT, RESOURCES, user_paths
from paperglean.settings import Section
from paperglean.settings import registry as sections
from paperglean.store.db import Database

BUNDLED = yaml.safe_load((RESOURCES / "settings.yaml").read_text())
LLM_HINT = " (the model, key and endpoint go in user/shared/.env as LLM_MODEL, LLM_API_KEY and LLM_BASE_URL)"


def _user_settings(text: str) -> None:
    user_paths().user_settings.write_text(text)


def _node(value: dict, path: tuple[str, ...]):
    for part in path:
        value = value.get(part) if isinstance(value, dict) else None
    return value


# The bundled settings.yaml cannot drift from the sections


def test_every_bundled_key_belongs_to_a_section_and_every_section_has_a_default():
    order = load_sections()
    assert set(BUNDLED) == {section.key for section in order}
    for section in order:
        for path, known in section.levels().items():
            node = _node(BUNDLED[section.key], path)
            assert isinstance(node, dict), f"{section.key} {path} is not a mapping in settings.yaml"
            assert set(node) <= known, f"{section.key}: settings.yaml has keys no section accepts"
        for dotted in set(section.keys or ()) - set(section.optional):
            *parents, last = dotted.split(".")
            node = _node(BUNDLED[section.key], tuple(parents))
            assert last in node, f"{section.key}.{dotted} has no default in settings.yaml and is not optional"
    assert load_settings(shared_only=True, credentials=False).warnings == ()


def test_settings_attributes_are_the_registered_sections():
    fields = {field.name for field in dataclasses.fields(Settings)} - {"pdf", "env", "warnings"}
    assert fields == {section.name for section in load_sections()}


def test_paper_tools_default_fetch_order_matches_the_bundled_settings():
    assert DEFAULT_FETCH_ORDER == tuple(BUNDLED["fulltext"]["order"])


def test_sections_load_in_module_order_whatever_was_imported_first():
    assert [section.key for section in load_sections()] == [
        "ingest", "sources", "feeds", "decision_overrides", "arxiv_window_days", "embedding", "llm", "gate",
        "discovery", "try_factor", "screening", "fulltext", "search", "web", "deep_read", "quality",
        "select", "read", "interest", "diversity",
    ]
    assert [section.load.__module__ for section in load_sections()][-1] == SECTION_MODULES[-1]


def test_a_section_key_and_attribute_register_once():
    with pytest.raises(ValueError, match="already registered"):
        sections.register(Section("gate", lambda value: value))
    with pytest.raises(ValueError, match="already filled"):
        sections.register(Section("other", lambda value: value, attribute="web_port"))
    with pytest.raises(ValueError, match="already registered"):
        sections.retire("journals", "again")


def test_no_module_imports_private_settings_helpers():
    offenders = []
    for path in (REPO_ROOT / "paperglean").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.ImportFrom) and node.module
                and (node.module == "paperglean.config" or node.module.startswith("paperglean.settings"))
                and any(alias.name.startswith("_") for alias in node.names)
            ):
                offenders.append(f"{path.relative_to(REPO_ROOT)}: from {node.module} import ...")
    assert offenders == []


# Unknown keys


@pytest.mark.parametrize(("override", "message"), [
    ("ingest:\n  backfill_years: 2\n", "ingest contains unknown parameters: backfill_years"),
    ("gate:\n  zeta: 1\n  alpha: 2\n", "gate contains unknown parameters: alpha, zeta"),
    ("discovery:\n  clusters: 3\n", "discovery contains unknown parameters: clusters"),
    ("fulltext:\n  sources: []\n", "fulltext contains unknown parameters: sources"),
    ("screening:\n  model: x\n", "screening contains unknown parameters: model"),
    (
        "embedding:\n  api_key: x\n",
        "embedding contains unknown parameters: api_key (keys and endpoints go in user/shared/.env as "
        "EMBED_API_KEY and EMBED_BASE_URL; provider options go under embedding.options.<provider>)",
    ),
])
def test_sections_that_rejected_unknown_keys_still_do(override, message):
    _user_settings(override)
    with pytest.raises(ConfigError) as error:
        load_settings()
    assert str(error.value) == message


def test_ignored_keys_still_load_and_become_warnings():
    _user_settings(
        "typo_setting: 1\n"
        "llm:\n  model: my-model\n  reasoning: {effort: low, summary: auto}\n"
        "web:\n  port: 58372\n  host: 0.0.0.0\n"
    )
    settings = load_settings(credentials=False)
    assert settings.llm.reasoning.effort == "low" and settings.llm.model is None and settings.web_port == 58372
    assert settings.warnings == (
        "typo_setting is not a setting and is ignored (known top-level keys: arxiv_window_days, decision_overrides, "
        "deep_read, discovery, diversity, embedding, feeds, fulltext, gate, ingest, interest, llm, quality, read, screening, search, select, sources, try_factor, "
        "web)",
        f"llm.model is not a setting and is ignored (known keys in llm: backend, options, reasoning, training_cutoff)"
        f"{LLM_HINT}",
        "llm.reasoning.summary is not a setting and is ignored (known keys in llm.reasoning: effort)",
        "web.host is not a setting and is ignored (known keys in web: port)",
    )


def test_wrong_types_report_before_unknown_keys():
    _user_settings("web: 8080\n")
    with pytest.raises(ConfigError, match="^web must be a mapping$"):
        load_settings()
    _user_settings("llm:\n  reasoning: high\n")
    with pytest.raises(ConfigError, match="^llm.reasoning must be a mapping$"):
        load_settings()


def test_retired_journals_block_names_the_user_file():
    _user_settings("journals:\n  backfill_years: 2\n")
    with pytest.raises(ConfigError, match="uses the old `journals:` block") as error:
        load_settings()
    assert str(error.value).startswith(str(user_paths().user_settings))


def test_check_warns_about_ignored_settings(monkeypatch, capsys):
    for key in ("LLM_API_KEY", "LLM_MODEL", "EMBED_API_KEY"):
        monkeypatch.setenv(key, "offline")
    _user_settings("llm:\n  store: true\n")
    settings = load_settings()
    for probe in ("_llm", "_embedding", "_openreview"):
        monkeypatch.setattr(check, probe, lambda *_: "Reachable")
    monkeypatch.setattr(check, "create_embedding_client", lambda _: object())
    monkeypatch.setattr(check, "prepare_seeds", lambda *_: {})
    monkeypatch.setattr(check, "schedule_action", lambda *_, **__: {"registered": False})
    paths = user_paths()
    paths.profile.write_text((Path(__file__).with_name("fixtures") / "profile_with_seeds.yaml").read_text())
    with Database(":memory:") as db:
        check.run_check(db, settings, paths, REPO_ROOT)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("WARN Settings")]
    assert lines == [
        f"WARN Settings — {paths.user_settings}: llm.store is not a setting and is ignored (known keys in llm: "
        f"backend, options, reasoning, training_cutoff){LLM_HINT}",
    ]


RETIRED_SHARES = (
    "no longer has an effect and is ignored; use discovery.tier_shares (high, medium and low tiers of clusters "
    "ranked by interest) instead"
)


def test_retired_discovery_shares_still_load_and_name_their_replacement(monkeypatch, capsys):
    # Settings files written for the near-or-far and core-or-adjacent splits keep loading.
    _user_settings("discovery:\n  adjacent_share: 0.9\n  core_share: 0.5\n  rebuild_days: 3\n")
    settings = load_settings(credentials=False)
    assert settings.discovery.rebuild_days == 3
    assert not hasattr(settings.discovery, "adjacent_share") and not hasattr(settings.discovery, "core_share")
    assert settings.discovery.tier_shares == (0.5, 0.3, 0.2)
    assert settings.warnings == (f"discovery.adjacent_share {RETIRED_SHARES}", f"discovery.core_share {RETIRED_SHARES}")
    # A key that never existed is still rejected.
    _user_settings("discovery:\n  adjacent_shares: 0.9\n")
    with pytest.raises(ConfigError, match="discovery contains unknown parameters: adjacent_shares"):
        load_settings(credentials=False)

    for key in ("LLM_API_KEY", "LLM_MODEL", "EMBED_API_KEY"):
        monkeypatch.setenv(key, "offline")
    _user_settings("discovery:\n  core_share: 0.5\n")
    settings = load_settings()
    for probe in ("_llm", "_embedding", "_openreview"):
        monkeypatch.setattr(check, probe, lambda *_: "Reachable")
    monkeypatch.setattr(check, "create_embedding_client", lambda _: object())
    monkeypatch.setattr(check, "prepare_seeds", lambda *_: {})
    monkeypatch.setattr(check, "schedule_action", lambda *_, **__: {"registered": False})
    paths = user_paths()
    paths.profile.write_text((Path(__file__).with_name("fixtures") / "profile_with_seeds.yaml").read_text())
    with Database(":memory:") as db:
        check.run_check(db, settings, paths, REPO_ROOT)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("WARN Settings")]
    assert lines == [f"WARN Settings — {paths.user_settings}: discovery.core_share {RETIRED_SHARES}"]
