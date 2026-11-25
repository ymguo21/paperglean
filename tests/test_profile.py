from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
import yaml

from paperglean.config import ConfigError, load_settings, load_web_port
from paperglean.paths import REPO_ROOT, UserPaths, user_ids
from paperglean.profile import load_profile

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/profile_with_seeds.yaml"


@pytest.fixture
def gate_defaults():
    return load_settings().gate


def test_load_profile_and_merge_gate_overrides(gate_defaults):
    profile = load_profile(FIXTURE, gate_defaults)
    topic, = profile.active_topics
    assert topic.id == "t_icl"
    assert topic.quota is None
    assert topic.seeds[0] == "arxiv:2601.98761"
    assert topic.seeds[3] == "title: Fake Seed: In-Context Induction"
    assert topic.gate.C == 0.2
    assert topic.gate.w_pos == {5: 3.0, 4: 1.0}
    assert topic.gate.w_neg == gate_defaults.w_neg
    assert topic.gate.n_background == gate_defaults.n_background
    assert profile.paths == {"interest": True, "explore": True}
    assert profile.version == 1
    assert profile.hash == sha256(FIXTURE.read_bytes()).hexdigest()


def test_example_template_includes_seeds_and_venue_quotas(gate_defaults):
    example_dir = REPO_ROOT / "user" / "alice.example"
    example = example_dir / "profile.yaml"
    profile = load_profile(example, gate_defaults)
    assert [topic.id for topic in profile.active_topics] == ["t_icl", "t_sc_perturbation"]
    assert all(len(topic.seeds) >= 5 for topic in profile.active_topics)
    assert profile.schedule.daily_at == "09:00"
    assert profile.schedule.timezone == "America/Los_Angeles"
    assert profile.arxiv_categories == ("cs.LG", "cs.AI", "stat.ML")
    assert profile.paths == {"interest": True, "explore": True}
    assert profile.quotas["interest"] == {"arxiv": 3, "iclr": 1, "neurips": 1, "jmlr": 1}
    assert profile.quotas["explore"] == {"iclr": 2, "neurips": 2, "jmlr": 1}
    assert profile.topic_quota(profile.active_topics[1]) == {"arxiv": 1, "natmi": 3}
    assert profile.tau_q == 3
    assert load_web_port(UserPaths(REPO_ROOT / "user", "alice.example")) == 58371
    assert (REPO_ROOT / "user" / "shared" / ".env.example").is_file()
    assert "alice.example" not in user_ids(REPO_ROOT / "user")
    assert "shared" not in user_ids(REPO_ROOT / "user")


def test_reject_four_seeds(tmp_path, gate_defaults):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw["topics"][0]["seeds"].pop()
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="found 4"):
        load_profile(profile_file, gate_defaults)
    raw["paths"] = {"interest": False}
    profile_file.write_text(yaml.safe_dump(raw))
    assert len(load_profile(profile_file, gate_defaults).active_topics[0].seeds) == 4


@pytest.mark.parametrize("topics", [None, []])
def test_explore_only_can_omit_topics(tmp_path, gate_defaults, topics):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw.pop("topics")
    if topics is not None:
        raw["topics"] = topics
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="requires at least one active topic"):
        load_profile(profile_file, gate_defaults)

    raw["paths"] = {"interest": False}
    profile_file.write_text(yaml.safe_dump(raw))
    profile = load_profile(profile_file, gate_defaults)
    assert profile.paths == {"interest": False, "explore": True}
    assert profile.active_topics == ()


@pytest.mark.parametrize("path", ["interest", "explore"])
def test_each_enabled_path_requires_a_positive_quota(tmp_path, gate_defaults, path):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw["quotas"][path] = {"jmlr": 0}
    if path == "interest":
        raw["topics"][1]["quota"] = {"arxiv": 2}
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=f"{path} path requires at least one positive quota"):
        load_profile(profile_file, gate_defaults)


@pytest.mark.parametrize("quota", [{"arxiv": 1, "natmi": 3}, {}])
def test_topic_quota_replaces_default_mapping(tmp_path, gate_defaults, quota):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw["topics"][0]["quota"] = quota
    raw["topics"].append({**raw["topics"][0], "id": "t_default"})
    del raw["topics"][-1]["quota"]
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(raw))
    profile = load_profile(profile_file, gate_defaults)
    explicit, inherited = profile.active_topics
    assert profile.topic_quota(explicit) == quota
    assert profile.topic_quota(explicit).get("iclr", 0) == 0
    assert profile.topic_quota(inherited) == raw["quotas"]["interest"]
    updated = replace(profile, quotas={**profile.quotas, "interest": {"colt": 2}})
    assert updated.topic_quota(inherited) == {"colt": 2}
    assert updated.topic_quota(explicit) == quota


def test_topic_quota_can_supply_all_interest_capacity(tmp_path, gate_defaults):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw["paths"] = {"explore": False}
    raw.pop("quotas")
    raw["topics"][0]["quota"] = {"arxiv": 2}
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(raw))
    profile = load_profile(profile_file, gate_defaults)
    assert profile.quotas == {"interest": {}, "explore": {}}
    assert profile.topic_quota(profile.active_topics[0]) == {"arxiv": 2}


@pytest.mark.parametrize(("path", "quota"), [("interest", {"unknown": 2}), ("explore", ["jmlr"])])
def test_disabled_path_quotas_are_validated(tmp_path, gate_defaults, path, quota):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw["paths"] = {path: False}
    raw["quotas"][path] = quota
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=rf"quotas\.{path}"):
        load_profile(profile_file, gate_defaults)


@pytest.mark.parametrize(
    ("topic_index", "patch", "message"),
    [
        (1, {"id": "t_icl"}, "Duplicate topic id"),
        (0, {"gate": {"C": -1}}, r"t_icl\.gate\.C"),
        (0, {"quota": None}, r"t_icl\.quota must be a mapping"),
        (1, {"quota": {"unknown": 1}}, r"Invalid venue ID in t_inactive\.quota"),
        (1, {"quota": {"jmlr": False}}, r"t_inactive\.quota\.jmlr must be an integer"),
    ],
)
def test_reject_invalid_topics(tmp_path, gate_defaults, topic_index, patch, message):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw["topics"][topic_index].update(patch)
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=message):
        load_profile(profile_file, gate_defaults)


def test_profile_hash_changes_with_raw_bytes(tmp_path, gate_defaults):
    profile = load_profile(FIXTURE, gate_defaults)
    edited_file = tmp_path / "interests.yaml"
    edited_file.write_bytes(FIXTURE.read_bytes() + b"\n")
    edited = load_profile(edited_file, gate_defaults)

    assert profile.hash != edited.hash
    assert profile.topics == edited.topics


@pytest.mark.parametrize(("field", "value"), [
    ("schedule", {"daily_at": "24:00"}),
    ("schedule", {"timezone": "Missing/Zone"}),
    ("arxiv_categories", ["cs.LG", "cs.LG"]),
    ("paths", {"interest": False, "explore": False}),
    ("paths", {"interest": 1}),
    ("paths", {"unrelated": True}),
    ("quotas", {"explore": {"arxiv": 1}}),
    ("quotas", {"interest": {"unknown": 1}}),
    ("quotas", {"discovery": {"jmlr": 1}}),
    ("tau_q", True),
])
def test_reject_invalid_personal_settings(tmp_path, gate_defaults, field, value):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw[field] = value
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=field):
        load_profile(path, gate_defaults)


@pytest.mark.parametrize("language", ["cn", "Chinese", None])
def test_reject_unsupported_output_language(tmp_path, gate_defaults, language):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw["output_language"] = language
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="output_language must be en or zh"):
        load_profile(profile_file, gate_defaults)


def test_accept_chinese_output_language(tmp_path, gate_defaults):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw["output_language"] = "zh"
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(raw))
    assert load_profile(profile_file, gate_defaults).output_language == "zh"
