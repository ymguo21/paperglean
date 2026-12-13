from hashlib import sha256
from pathlib import Path

import pytest
import yaml

from paperglean.config import ConfigError, load_settings, load_web_port
from paperglean.paths import REPO_ROOT, UserPaths, user_ids
from paperglean.profile import InterestQuota, QualityPreferences, load_profile

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/profile_with_seeds.yaml"


@pytest.fixture
def gate_defaults():
    return load_settings().gate


def test_load_profile_and_merge_gate_overrides(gate_defaults):
    profile = load_profile(FIXTURE, gate_defaults)
    topic, = profile.active_topics
    assert topic.id == "t_icl"
    assert topic.interest == InterestQuota(counts={"arxiv": 3, "published": 3}, venues=("iclr", "neurips", "jmlr"))
    assert profile.topics[1].interest == InterestQuota()
    assert topic.seeds[0] == "arxiv:2601.98761"
    assert topic.seeds[3] == "title: Fake Seed: In-Context Induction"
    assert topic.gate.C == 0.2
    assert topic.gate.w_seed == gate_defaults.w_seed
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
    assert profile.feeds == ("arxiv",) and profile.arxiv_categories == ("cs.LG", "cs.AI", "stat.ML")
    assert profile.paths == {"interest": True, "explore": True}
    assert profile.quotas == {"explore": {"iclr": 2, "neurips": 2, "jmlr+natmi": 1}}
    assert list(profile.quality_preferences) == ["ml", "ai4bio"]
    assert [topic.interest for topic in profile.active_topics] == [
        InterestQuota(counts={"arxiv": 3, "published": 3}, venues=("iclr", "neurips", "jmlr")),
        InterestQuota(counts={"arxiv": 1, "published": 3}, venues=("natmi",)),
    ]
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
    if path == "interest":
        raw["topics"][0]["interest"] = {"arxiv": 0, "published": {"count": 0, "venues": ["jmlr"]}}
        # An inactive topic's counts do not count.
        raw["topics"][1]["interest"] = {"arxiv": 2}
    else:
        raw["quotas"]["explore"] = {"jmlr": 0}
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=f"{path} path requires at least one positive quota"):
        load_profile(profile_file, gate_defaults)


def test_topic_interest_counts_feeds_alone_and_published_venues_together(tmp_path, gate_defaults):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw["topics"][0]["interest"] = {"published": {"count": 2, "venues": ["icml", "iclr"]}, "arxiv": 1}
    raw["topics"].append({**raw["topics"][0], "id": "t_quiet", "interest": {
        "arxiv": 0, "published": {"count": 0, "venues": ["jmlr"]},
    }})
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(raw, sort_keys=False))
    profile = load_profile(profile_file, gate_defaults)
    busy, quiet = profile.active_topics
    assert busy.interest.queues() == {"published": 2, "arxiv": 1}
    assert busy.interest.venues_of("published") == {"icml", "iclr"}
    assert busy.interest.venues_of("arxiv") == {"arxiv"}
    # Zero counts give a topic no Interest cards; its venues stay listed for an extra round.
    assert quiet.interest.queues() == {}
    assert quiet.interest.venues == ("jmlr",)


def test_an_active_topic_sets_its_own_interest_while_the_interest_path_is_on(tmp_path, gate_defaults):
    raw = yaml.safe_load(FIXTURE.read_text())
    del raw["topics"][0]["interest"]
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=r"t_icl\.interest is required for an active topic"):
        load_profile(profile_file, gate_defaults)
    raw["paths"] = {"interest": False}
    profile_file.write_text(yaml.safe_dump(raw))
    assert load_profile(profile_file, gate_defaults).active_topics[0].interest == InterestQuota()


@pytest.mark.parametrize(("change", "message"), [
    ({"quotas": {"interest": {"arxiv": 3, "iclr": 1}, "explore": {}}},
     r"quotas\.interest is replaced by each active topic's own `interest`"),
    ({"quota": {"arxiv": 1}}, r"t_icl\.quota is replaced by t_icl\.interest"),
])
def test_old_interest_quotas_name_the_topic_interest_that_replaces_them(tmp_path, gate_defaults, change, message):
    raw = yaml.safe_load(FIXTURE.read_text())
    if "quota" in change:
        raw["topics"][0].update(change)
    else:
        raw.update(change)
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=message) as error:
        load_profile(profile_file, gate_defaults)
    assert "published: {count: 3, venues: [iclr, icml, neurips]}" in str(error.value)


@pytest.mark.parametrize(("path", "where", "value", "message"), [
    ("interest", "topic", {"unknown": 2}, r"Invalid feed ID in t_icl\.interest"),
    ("explore", "quotas", ["jmlr"], r"quotas\.explore"),
])
def test_disabled_path_quotas_are_validated(tmp_path, gate_defaults, path, where, value, message):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw["paths"] = {path: False}
    if where == "topic":
        raw["topics"][0]["interest"] = value
    else:
        raw["quotas"][path] = value
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=message):
        load_profile(profile_file, gate_defaults)


@pytest.mark.parametrize(
    ("topic_index", "patch", "message"),
    [
        (1, {"id": "t_icl"}, "Duplicate topic id"),
        (0, {"gate": {"C": -1}}, r"t_icl\.gate\.C"),
        (0, {"interest": None}, r"t_icl\.interest must be a mapping"),
        (1, {"interest": {"unknown": 1}}, r"Invalid feed ID in t_inactive\.interest"),
        (1, {"interest": {"arxiv": False}}, r"t_inactive\.interest\.arxiv must be an integer"),
        (0, {"interest": {"iclr": 1}}, r"t_icl\.interest\.iclr: iclr is a conference; list it in "
                                       r"t_icl\.interest\.published\.venues"),
        (0, {"interest": {"published": {"count": 2}}}, r"published\.venues must list the conferences or journals"),
        (0, {"interest": {"published": {"venues": ["jmlr"]}}}, r"published\.count must be an integer"),
        (0, {"interest": {"published": {"count": 1, "venues": "jmlr"}}}, r"published\.venues must be a list"),
        (0, {"interest": {"published": {"count": 1, "venues": ["arxiv"]}}}, r"'arxiv' is a daily feed"),
        (0, {"interest": {"published": {"count": 1, "venues": ["unknown"]}}},
         r"Invalid venue ID in t_icl\.interest\.published\.venues"),
        (0, {"interest": {"published": {"count": 1, "venues": ["jmlr", "jmlr"]}}}, r"lists a venue more than once"),
        (0, {"interest": {"published": {"count": 1, "venues": ["jmlr"], "weights": {}}}},
         r"published may only define count and venues"),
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


def test_seeds_accept_doi_refs_and_reject_bad_or_duplicate_ones(tmp_path, gate_defaults):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw["topics"][0]["seeds"].append("doi:10.1038/s41592-024-02523-z")
    raw["topics"][0]["seeds"].append({"doi": "10.1101/2024.12.16.628673"})
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(raw))
    seeds = load_profile(profile_file, gate_defaults).active_topics[0].seeds
    assert seeds[-2:] == ("doi:10.1038/s41592-024-02523-z", "doi:10.1101/2024.12.16.628673")
    for extra, message in (
        ("doi:not-a-doi", "Invalid DOI"),
        ("DOI:10.1038/S41592-024-02523-Z", "must start with arxiv:, doi: or title:"),
        ("pmid:39609566", "must start with arxiv:, doi: or title:"),
    ):
        raw["topics"][0]["seeds"].append(extra)
        profile_file.write_text(yaml.safe_dump(raw))
        with pytest.raises(ConfigError, match=message):
            load_profile(profile_file, gate_defaults)
        raw["topics"][0]["seeds"].pop()
    raw["topics"][0]["seeds"].append("doi:10.1038/S41592-024-02523-Z")
    profile_file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="Duplicate seed"):
        load_profile(profile_file, gate_defaults)


def _with(tmp_path, gate_defaults, **changes):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw.update(changes)
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return load_profile(path, gate_defaults)


def test_explore_quotas_are_sets_of_venues_each_with_a_count(tmp_path, gate_defaults):
    profile = _with(tmp_path, gate_defaults, quotas={"explore": {"colt": 3, "jmlr + icml": 5}})
    assert profile.quotas["explore"] == {"colt": 3, "jmlr+icml": 5}
    for explore, message in (
        ({"jmlr+icml": 2, "icml": 1}, r"icml is listed in both jmlr\+icml and icml"),
        ({"jmlr+jmlr": 2}, "jmlr is listed twice in that set"),
        ({"jmlr+arxiv": 2}, "'arxiv' is a daily feed"),
        ({"jmlr+nope": 2}, r"Invalid venue ID in quotas\.explore\.jmlr\+nope: 'nope'"),
    ):
        with pytest.raises(ConfigError, match=message):
            _with(tmp_path, gate_defaults, quotas={"explore": explore})


def test_quality_preferences_are_grouped_by_contribution_profile(tmp_path, gate_defaults):
    profile = _with(tmp_path, gate_defaults, quality_preferences={
        "ml": {"prefer": ["A"], "avoid": []}, "ai4bio": {"prefer": [], "avoid": ["B"]},
    })
    assert profile.preferences_for("ai4bio").avoid == ("B",)
    assert profile.preferences_for("statistics") == QualityPreferences()
    for value, message in (
        ({"prefer": ["A"], "avoid": []}, "grouped by contribution profile"),
        ({"ml": {"prefer": ["A"]}}, r"quality_preferences\.ml\.avoid must be a list"),
        ({"ml": {"prefer": [], "avoid": [], "neutral": []}}, "may only define prefer and avoid"),
        ({"Bad-Id": {"prefer": [], "avoid": []}}, "is not a contribution profile id"),
    ):
        with pytest.raises(ConfigError, match=message):
            _with(tmp_path, gate_defaults, quality_preferences=value)
