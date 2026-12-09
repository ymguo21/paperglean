import pytest
import yaml

from paperglean.config import ConfigError, load_settings
from paperglean.models import DecisionType
from paperglean.paths import RESOURCES, shared_paths, user_paths

SETTINGS = RESOURCES / "settings.yaml"


def test_load_settings_and_credentials(monkeypatch):
    dotenv = shared_paths().env_file
    dotenv.write_text(
        "EMBED_API_KEY=fake-from-file\nLLM_API_KEY=fake-file-value\n"
        "LLM_MODEL=offline-llm\nEMBED_MODEL=offline-embedding\n"
        "LLM_BASE_URL=https://llm.example.test/v1\nEMBED_BASE_URL=https://embed.example.test\n"
    )
    monkeypatch.delenv("EMBED_API_KEY", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "fake-process-value")

    settings = load_settings()

    assert settings.env["EMBED_API_KEY"] == "fake-from-file"
    assert settings.env["LLM_API_KEY"] == "fake-process-value"
    assert "fake-process-value" not in repr(settings)
    assert settings.ingest.journal_backfill_years == 3
    assert settings.decision_overrides == {}
    assert settings.llm.model == "offline-llm"
    assert settings.embedding.model == "offline-embedding"
    assert settings.embedding.space == "offline-embedding"
    assert settings.env["LLM_BASE_URL"] == "https://llm.example.test/v1"
    assert settings.env["EMBED_BASE_URL"] == "https://embed.example.test"


def test_load_bundled_settings_without_user_file():
    assert not user_paths().user_settings.exists()
    settings = load_settings()
    assert settings.gate.C == 100
    assert settings.llm.reasoning.effort == "high"
    assert settings.sources["natmi"]["article_types"] == ["Article"]
    assert settings.pdf.timeout_seconds == 30
    assert settings.pdf.max_bytes == 52_428_800
    assert settings.embedding.dimensions == 768 and settings.embedding.api_key_env == "EMBED_API_KEY"
    assert settings.llm.store is False and settings.llm.invalid_output_retries == 1
    assert settings.warnings == ()


def test_system_values_are_not_user_settings():
    user_paths().user_settings.write_text(
        "embedding:\n  dimensions: 3\n"
        "llm:\n  store: true\n  invalid_output_retries: 5\n"
        "pdf:\n  timeout_seconds: 1.5\n"
    )
    settings = load_settings()
    assert settings.embedding.dimensions == 3 and settings.embedding.api_key_env == "EMBED_API_KEY"
    assert settings.llm.store is False and settings.llm.invalid_output_retries == 1
    assert settings.pdf.timeout_seconds == 30
    assert settings.warnings == (
        "pdf is not a setting and is ignored (known top-level keys: arxiv_window_days, decision_overrides, "
        "deep_read, discovery, embedding, feeds, fulltext, gate, ingest, interest, llm, quality, screening, search, select, "
        "sources, try_factor, "
        "web)",
        "llm.invalid_output_retries is not a setting and is ignored (known keys in llm: backend, options, reasoning, "
        "training_cutoff) (the model, key and endpoint go in user/shared/.env as LLM_MODEL, LLM_API_KEY and "
        "LLM_BASE_URL)",
        "llm.store is not a setting and is ignored (known keys in llm: backend, options, reasoning, training_cutoff) "
        "(the model, key and endpoint go in user/shared/.env as LLM_MODEL, LLM_API_KEY and LLM_BASE_URL)",
    )


def test_llm_model_comes_from_environment(monkeypatch):
    user_paths().user_settings.write_text("llm:\n  model: settings-model\n")
    dotenv = shared_paths().env_file
    dotenv.write_text("LLM_MODEL=\n")
    with pytest.raises(ConfigError, match="LLM_MODEL"):
        load_settings().require_llm_model()

    dotenv.write_text("LLM_MODEL=file-model\n")
    assert load_settings().require_llm_model() == "file-model"
    monkeypatch.setenv("LLM_MODEL", "process-model")
    assert load_settings().require_llm_model() == "process-model"
    assert load_settings(credentials=False).llm.model is None


def test_deep_merge_user_settings():
    user_paths().user_settings.write_text(
        "gate:\n  C: 4\n"
        "sources:\n  natmi:\n    article_types: [Review]\n"
        "embedding:\n  model: other-embedding\n"
    )
    settings = load_settings()
    assert (settings.gate.C, settings.gate.n_background) == (4, 5000)
    assert settings.sources["natmi"]["article_types"] == ["Review"]
    assert settings.sources["natmi"] == {"article_types": ["Review"]}
    assert settings.embedding.provider == "google" and settings.embedding.model == "other-embedding"


def test_deep_read_skills_default_to_the_project_skills_and_accept_plugin_skills():
    assert load_settings().deep_read.explain_skill == "paperglean-explainer"
    user_paths().user_settings.write_text("deep_read:\n  archive_skill: paper-reading:paper-archiver\n")
    settings = load_settings()
    assert settings.deep_read.explain_skill == "paperglean-explainer"
    assert settings.deep_read.archive_skill == "paper-reading:paper-archiver"


def test_reject_invalid_user_override():
    user_paths().user_settings.write_text("gate:\n  C: 0\n")
    with pytest.raises(ConfigError, match=r"gate\.C"):
        load_settings()


def test_removed_arxiv_setting_is_ignored():
    user_paths().user_settings.write_text("arxiv:\n  request_interval_seconds: 1\n")
    settings = load_settings()
    assert not hasattr(settings, "arxiv")
    assert settings.warnings[0].startswith("arxiv is not a setting and is ignored (known top-level keys: ")


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("gate", "C", 0),
        ("gate", "n_background", -1),
        ("discovery", "papers_per_cluster", 9),
        ("discovery", "rebuild_days", -1),
        ("select", "tier_draws", 0.4),
        ("deep_read", "explain_skill", "two words"),
        ("deep_read", "archive_skill", ""),
    ],
)
def test_reject_invalid_settings(tmp_path, section, key, value):
    settings_file = tmp_path / "settings.yaml"
    raw = yaml.safe_load(SETTINGS.read_text())
    raw[section][key] = value
    settings_file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=rf"{section}\.{key}"):
        load_settings(settings_file)


def test_decision_overrides_validate_venue_and_tier(tmp_path):
    settings_file = tmp_path / "settings.yaml"
    raw = yaml.safe_load(SETTINGS.read_text())
    raw["decision_overrides"] = {"iclr-2026": {"Featured": "spotlight"}}
    settings_file.write_text(yaml.safe_dump(raw))
    assert load_settings(settings_file).decision_overrides == {"iclr-2026": {"Featured": DecisionType.SPOTLIGHT}}
    raw["decision_overrides"] = {"jmlr": {"Featured": "spotlight"}, "natmi-2026": {"Cover": "oral"}, "iclr": {}}
    settings_file.write_text(yaml.safe_dump(raw))
    assert load_settings(settings_file).decision_overrides == {
        "jmlr": {"Featured": DecisionType.SPOTLIGHT}, "natmi-2026": {"Cover": DecisionType.ORAL}, "iclr": {},
    }
    raw["decision_overrides"] = {"arxiv": {"Featured": "spotlight"}}
    settings_file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="Invalid venue id"):
        load_settings(settings_file)
    raw["decision_overrides"] = {"unknown-2026": {"Featured": "spotlight"}}
    settings_file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="Invalid venue id"):
        load_settings(settings_file)


def test_edition_overrides_add_the_editions_labels_to_the_venues():
    from paperglean.sources.settings import edition_overrides

    overrides = {"jmlr": {"A": DecisionType.POSTER, "*": DecisionType.UNTIERED}, "jmlr-2025": {"A": DecisionType.ORAL}}
    assert edition_overrides(overrides, "jmlr", 2025) == {"A": DecisionType.ORAL, "*": DecisionType.UNTIERED}
    assert edition_overrides(overrides, "jmlr", 2024) == overrides["jmlr"]
    assert edition_overrides(overrides, "jmlr", None) == overrides["jmlr"]
    assert edition_overrides(overrides, "natmi", 2025) == {}


def test_venue_quality_and_explore_percentile_defaults_overrides_and_validation(tmp_path):
    settings = load_settings()
    # arXiv is a feed id: an unreviewed preprint sits near the 30th percentile of accepted big-three papers.
    assert settings.select.venue_quality == {"jmlr": 0.85, "natmi": 0.9, "arxiv": 0.3}
    assert settings.select.explore_min_percentile == 0.9
    user = user_paths().user_settings
    user.write_text("select:\n  venue_quality: {colt: 0.7, jmlr: 0.8, arxiv: 0.4}\n  explore_min_percentile: 0.95\n")
    settings = load_settings()
    assert settings.select.venue_quality == {"jmlr": 0.8, "natmi": 0.9, "arxiv": 0.4, "colt": 0.7}
    assert settings.select.explore_min_percentile == 0.95
    for text, message in (
        ("select: {venue_quality: {nowhere: 0.5}}", "Invalid venue id in select.venue_quality: 'nowhere'"),
        ("select: {venue_quality: {jmlr: 1.5}}", "select.venue_quality.jmlr must be between 0 and 1"),
        ("select: {explore_min_percentile: 2}", "select.explore_min_percentile must be between 0 and 1"),
    ):
        user.write_text(text + "\n")
        with pytest.raises(ConfigError, match=message):
            load_settings()
