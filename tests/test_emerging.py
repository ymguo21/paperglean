import json
import re
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import yaml
from openai import APIConnectionError

from paperglean.config import load_settings
from paperglean.discovery import discover, emerging_summary, ensure_map, print_discover
from paperglean.emerging import (
    _THEME_SCHEMA,
    calibrate,
    candidates,
    pre_groups,
    theme_instructions,
    validate_themes,
)
from paperglean.feedback import write_feedback
from paperglean.gate import fit_preview_gate
from paperglean.models import Bucket, DecisionType, SourceRecord, Status
from paperglean.profile import load_profile
from paperglean.store.db import Database

ROOT = Path(__file__).resolve().parents[1]
DAY = date(2026, 11, 21)
DIM = 8
# Two areas (first axis vs second axis), each with three tight groups on their own extra axis, in a pool of
# unrelated papers: same-group pairs have cosine near 1, same-area pairs 0.5, and random pairs rarely more.
GROUPS = {
    "a1": (0, 2, "speculative decoding draft verification"),
    "a2": (0, 3, "transformer expressivity circuits"),
    "a3": (0, 4, "positional encoding length generalization"),
    "b1": (1, 5, "protein structure folding"),
    "b2": (1, 6, "single-cell perturbation response"),
    "b3": (1, 7, "molecular property graph"),
}
OUTPUT = json.loads((ROOT / "tests/fixtures/screen/suggested.json").read_text())
GIST = OUTPUT["summary"]["gist"]


def _settings():
    settings = load_settings()
    return replace(
        settings,
        embedding=replace(settings.embedding, dimensions=DIM),
        discovery=replace(settings.discovery, papers_per_cluster=10),
        llm=replace(settings.llm, model="offline-model"),
        env={"LLM_API_KEY": "offline"},
    )


def _vector(group, rng, spread=0.01):
    area, axis, _ = GROUPS[group]
    vector = np.zeros(DIM)
    vector[area], vector[axis] = 1.0, 1.0
    return vector + rng.normal(0, spread, DIM)


def _add(db, settings, title, vector, *, feed_day=None, arxiv_id=None):
    feed = feed_day is not None
    paper_id = db.upsert_paper(SourceRecord(
        title=title, abstract="Abstract", authors=(), paper_date=feed_day if feed else DAY - timedelta(days=30),
        bucket=Bucket.FEED if feed else Bucket.CONFERENCE, venue=None if feed else "ICLR",
        venue_year=None if feed else 2026, decision_type=None if feed else DecisionType.ORAL,
        url=f"https://example.test/{title.replace(' ', '-')}", source="fixture", source_id=title, arxiv_id=arxiv_id,
    ))
    db.set_status(paper_id, Status.EMBEDDED)
    db.save_embedding(paper_id, settings.embedding.model, np.asarray(vector))
    return paper_id


class Fixture(SimpleNamespace):
    def card(self, group, *, interest=None, deep=False, topic_id=None, run_date=DAY - timedelta(days=1), suggested=None):
        """Publish a card for the next unused paper of a group and record the feedback on it."""
        paper_id = self.groups[group].pop(0)
        self.numbers[run_date] = card_no = self.numbers.get(run_date, 0) + 1
        self.db.conn.execute(
            """
            INSERT INTO screenings (paper_id, run_date, path, queue, gate_score, llm_model, profile_hash,
                                    output_json, quality, topic_id, suggested_topic, passed, card_no)
            VALUES (?, ?, 'explore', 'explore.iclr', NULL, 'fixture', 'hash', ?, 4, ?, ?, 1, ?)
            """,
            (paper_id, run_date.isoformat(), json.dumps(OUTPUT), topic_id, suggested, card_no),
        )
        ref = f"{run_date}/{card_no}"
        if interest is not None or deep:
            write_feedback(self.db, ref, interest=interest, deep=deep or None)
        return ref


@pytest.fixture
def pool(tmp_path):
    settings = _settings()
    profile = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    db = Database(":memory:")
    rng = np.random.default_rng(0)
    groups = {}
    for group, (_, _, words) in GROUPS.items():
        groups[group] = [_add(db, settings, f"{words} study {index}", _vector(group, rng)) for index in range(20)]
    # Recent and old feed papers about perturbation response, for the preview's "per week" figure.
    recent = [_add(db, settings, f"perturbation feed {index}", _vector("b2", rng), feed_day=DAY - timedelta(days=2),
                   arxiv_id=f"2611.{10000 + index}") for index in range(3)]
    old = [_add(db, settings, f"perturbation archive {index}", _vector("b2", rng), feed_day=DAY - timedelta(days=60))
           for index in range(2)]
    for index in range(250):
        _add(db, settings, f"unrelated study {index}", rng.normal(size=DIM))
    ensure_map(db, settings, DAY)
    yield Fixture(db=db, settings=settings, profile=profile, groups=groups, recent=recent, old=old, numbers={},
                  gate_dir=tmp_path / "gate", themes=tmp_path / "data" / "topic-themes.json")
    db.close()


class FakeLLM:
    """Answer theme requests through the built-in Responses backend; any further call fails the test."""

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.requests = []
        self.responses = SimpleNamespace(create=self.create)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def close(self):
        pass

    def create(self, **request):
        self.requests.append(request)
        assert self.outputs, "unexpected LLM call"
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return SimpleNamespace(status="completed", output_text=json.dumps(output), usage=None)

    def install(self, monkeypatch):
        monkeypatch.setattr("paperglean.llm.openai_responses.OpenAI", lambda **_: self)
        return self


def _theme(members, name="Single-cell perturbation response prediction", relation="new", related=None):
    return {
        "name": name, "description": "Predicting how cells respond to genetic or chemical perturbations.",
        "members": members, "relation": relation, "related_topic_id": related,
        "reason": "Each paper predicts single-cell responses to perturbations.",
    }


def _write_gate(gate_dir, coefficients, *, median_rank=80.0):
    """A trained t_alpha gate and its status report, as `train_gate` writes them."""
    (gate_dir / "models").mkdir(parents=True)
    (gate_dir / "models" / "v1.json").write_text(json.dumps({
        "model_version": "v1", "embedding_model": _settings().embedding.space,
        "topics": {"t_alpha": {"coefficients": coefficients, "intercept": -2.0}},
    }))
    (gate_dir / "t_alpha.yaml").write_text(yaml.safe_dump({
        "topic_id": "t_alpha", "name": "Topic Alpha", "model_version": "v1", "seeds": [],
        "positives": {"seeds": 5, "feedback": 0}, "negatives": {"explicit": 0, "background": 100},
        "metrics": {"explicit_auc": None, "pool_top10": [], "seed_loo": {"median_rank": median_rank},
                    "screening": {"screened": 0, "mismatched": 0, "mismatch_rate": None}},
    }))


def _engaged(pool):
    """Three engaged b2 cards (5, 4, deep-marked), one engaged b3 card, and cards that are not candidates."""
    refs = {
        "b2": [pool.card("b2", interest=5, run_date=DAY - timedelta(days=3)),
               pool.card("b2", interest=4, run_date=DAY - timedelta(days=2)),
               pool.card("b2", deep=True, topic_id="t_retired")],
        "b3": [pool.card("b3", interest=4, suggested="Molecular graphs")],
    }
    pool.card("a2", interest=5, topic_id="t_alpha")  # placed under an active topic
    pool.card("b1", interest=2)  # disliked
    pool.card("b1", interest=3, deep=True)  # a rating wins over a deep mark
    pool.card("b1")  # no feedback
    return refs


def test_candidates_are_engaged_cards_screening_placed_outside_the_active_topics(pool):
    refs = _engaged(pool)
    found = candidates(pool.db, pool.profile)
    newest_first = [refs["b2"][2], refs["b3"][0], refs["b2"][1], refs["b2"][0]]
    assert [card["ref"] for card in found] == sorted(newest_first, reverse=True)
    by_ref = {card["ref"]: card for card in found}
    assert by_ref[refs["b2"][2]]["deep_marked"] and by_ref[refs["b2"][2]]["interest"] is None
    assert by_ref[refs["b3"][0]]["suggested_topic"] == "Molecular graphs"
    assert all(card["gist"] == GIST and card["path"] == "explore" for card in found)
    assert [card["ref"] for card in candidates(pool.db, pool.profile, limit=2)] == [card["ref"] for card in found[:2]]


def test_pre_groups_cut_at_the_calibrated_percentile_of_random_pairs():
    rng = np.random.default_rng(1)
    pool = np.stack([rng.normal(size=DIM) for _ in range(300)])
    pool /= np.linalg.norm(pool, axis=1, keepdims=True)
    calibration = calibrate(pool, "space", DIM)
    assert calibration.sample == 300 and len(calibration.quantiles) == 101
    assert calibration.percentile(calibration.threshold) == pytest.approx(95, abs=0.5)
    assert calibration.percentile(1.0) == 100 and calibration.percentile(-1.0) == 0
    base = rng.normal(size=DIM)
    vectors = {1: base + rng.normal(0, 0.05, DIM), 2: rng.normal(size=DIM), 3: base + rng.normal(0, 0.05, DIM),
               4: -base}
    assert pre_groups([4, 3, 2, 1, 9], vectors, calibration.threshold) == [[3, 1]]
    assert pre_groups([1], vectors, calibration.threshold) == []
    assert calibrate(pool[:2], "space", DIM) is None


def test_theme_validation_drops_unknown_refs_thin_themes_and_unknown_topics():
    refs = ["2026-11-20/1", "2026-11-20/2", "2026-11-20/3", "2026-11-20/4"]
    output = {"themes": [
        _theme([" 2026-11-20/1", "2026-11-20/2", "2026-11-20/2", "1999-01-01/1"], name="  Perturbation   response "),
        _theme(["2026-11-20/2", "2026-11-20/3"], name="Reuses a member"),
        _theme(["2026-11-20/3", "2026-11-20/4"], name="Part of alpha", relation="part_of_topic", related="t_alpha"),
        _theme(["2026-11-20/3", "2026-11-20/4"], name="Unknown topic", relation="broaden_topic", related="t_gone"),
        _theme(["2026-11-20/4", "missing"], name="Too thin"),
        _theme(refs, name=""),
        "not a theme",
    ]}
    themes = validate_themes(output, refs, ["t_alpha", "t_beta"])
    assert [(theme["name"], theme["members"], theme["relation"], theme["related_topic_id"]) for theme in themes] == [
        ("Perturbation response", ["2026-11-20/1", "2026-11-20/2"], "new", None),
        ("Part of alpha", ["2026-11-20/3", "2026-11-20/4"], "part_of_topic", "t_alpha"),
    ]
    relabeled = validate_themes(
        {"themes": [_theme(refs[:2], relation="broaden_topic", related="t_gone")]}, refs, ["t_alpha"],
    )
    assert (relabeled[0]["relation"], relabeled[0]["related_topic_id"]) == ("new", None)
    assert validate_themes({"themes": [_theme(refs[:2], related="t_alpha")]}, refs, ["t_alpha"])[0][
        "related_topic_id"] is None


def test_preview_gate_uses_the_papers_as_seeds_against_a_random_background(pool):
    vectors = pool.db.embedding_vectors(pool.settings.embedding.space, DIM)
    members = pool.groups["b2"][:3]
    model = fit_preview_gate(members, vectors, pool.settings.gate, exclude=pool.groups["b2"][3:])
    scores = {paper_id: float(model.probabilities(vector[np.newaxis])[0]) for paper_id, vector in vectors.items()}
    assert min(scores[paper_id] for paper_id in pool.groups["b2"]) > max(scores[paper_id] for paper_id in pool.groups["a1"])
    with pytest.raises(ValueError, match="embedding"):
        fit_preview_gate([10**9], vectors, pool.settings.gate)


def test_discover_drafts_themes_in_one_call_grounds_them_and_caches_them(pool, monkeypatch):
    refs = _engaged(pool)
    b2_axis = [0.0] * DIM
    b2_axis[6] = 12.0
    _write_gate(pool.gate_dir, b2_axis)
    client = FakeLLM({"themes": [
        _theme([*refs["b2"], "2026-01-01/9"]),
        _theme([refs["b3"][0]], name="Molecular graphs"),
    ]}).install(monkeypatch)

    report = discover(pool.db, pool.settings, pool.profile, today=DAY, gate_dir=pool.gate_dir,
                      themes_path=pool.themes)

    (request,) = client.requests
    assert request["text"]["format"] == {
        "type": "json_schema", "name": "topic_themes", "strict": True, "schema": _THEME_SCHEMA,
    }
    assert request["reasoning"] == {"effort": "medium"}
    assert request["input"][0] == {"role": "developer", "content": theme_instructions(pool.profile)}
    assert "`reason`: one or two sentences in English" in request["input"][0]["content"]
    content = request["input"][1]["content"]
    assert "- t_alpha | Topic Alpha | Synthetic vectors with a positive first component." in content
    assert f"| {GIST} | Molecular graphs" in content and content.count(GIST) == 4
    groups_hint = content.split("Embedding groups (refs; a hint only):\n")[1]
    assert groups_hint == "- " + ", ".join(sorted(refs["b2"], reverse=True))

    assert report["drafts"] == {
        "source": "llm", "candidates": 4, "themes": 1, "failed": 0, "calls": 1,
        "tokens_in": 0, "tokens_cached": 0, "tokens_out": 0,
    }
    (theme,) = report["emerging"]
    assert theme["name"] == "Single-cell perturbation response prediction" and theme["source"] == "llm"
    assert (theme["relation"], theme["related_topic_id"], theme["related_topic"]) == ("new", None, None)
    assert [card["ref"] for card in theme["cards"]] == refs["b2"]
    assert theme["cohesion"]["mean_cosine"] > 0.99 and theme["cohesion"]["percentile"] > 95
    preview = theme["preview"]
    assert preview["rough"] and preview["papers"] == 3 and preview["window_days"] == 7
    assert preview["note"].startswith("Rough: a gate trained on only 3 papers")
    # The rest of the b2 group and the five feed papers match (with a few unrelated papers: three seeds make a
    # loose gate); three of the feed papers are recent.
    assert 17 + 5 <= preview["pool_matches"] <= 17 + 5 + 10 and preview["recent_feed_matches"] == 3
    seeds = preview["seed_candidates"]
    assert len(seeds) == 8 and [paper["score"] for paper in seeds] == sorted((p["score"] for p in seeds), reverse=True)
    member_titles = {card["title"] for card in theme["cards"]}
    assert all("perturbation" in paper["title"] and paper["title"] not in member_titles for paper in seeds)
    feed_seed = next(paper for paper in seeds if paper["title"].startswith("perturbation feed"))
    assert feed_seed["seed_ref"].startswith("arxiv:2611.") and feed_seed["venue"] == "arXiv"
    assert theme["near_topics"] == [{"topic_id": "t_alpha", "topic": "Topic Alpha",
                                     "probability": theme["near_topics"][0]["probability"]}]
    assert theme["near_topics"][0]["probability"] > 0.8
    assert [card["ref"] for card in report["other_liked"]] == refs["b3"]
    assert report["topic_health"] == [{
        "topic_id": "t_alpha", "topic": "Topic Alpha", "attention": ["seeds_poorly_recovered"],
        "seed_median_rank": 80.0, "mismatch_rate": None,
    }]

    cache = json.loads(pool.themes.read_text())
    assert cache["drafts"]["model"] == "offline-model" and len(cache["drafts"]["themes"]) == 1
    assert cache["embedding"]["space"] == pool.settings.embedding.space

    # An unchanged situation reuses the drafts; so does --no-llm, even under another model.
    again = discover(pool.db, pool.settings, pool.profile, today=DAY, gate_dir=pool.gate_dir, themes_path=pool.themes)
    assert again["drafts"]["source"] == "cache" and again["emerging"][0]["name"] == theme["name"]
    other_model = replace(pool.settings, llm=replace(pool.settings.llm, model="another-model"))
    offline = discover(pool.db, other_model, pool.profile, label=False, today=DAY, gate_dir=pool.gate_dir,
                       themes_path=pool.themes)
    assert offline["drafts"]["source"] == "cache" and offline["labels"] is None
    assert len(client.requests) == 1

    # A changed topic scope invalidates the drafts: --no-llm falls back to the embedding groups.
    narrowed = replace(pool.profile, topics=(
        replace(pool.profile.topics[0], description="Narrower scope."), *pool.profile.topics[1:],
    ))
    fallback = discover(pool.db, pool.settings, narrowed, label=False, today=DAY, gate_dir=pool.gate_dir,
                        themes_path=pool.themes)
    assert fallback["drafts"]["source"] == "embedding" and fallback["drafts"]["calls"] == 0
    (group,) = fallback["emerging"]
    assert group["name"] is None and group["source"] == "embedding" and group["relation"] is None
    assert sorted(card["ref"] for card in group["cards"]) == sorted(refs["b2"]) and group["preview"] is not None


def test_a_failed_draft_falls_back_to_embedding_groups(pool, monkeypatch):
    refs = _engaged(pool)
    outage = APIConnectionError(request=httpx.Request("POST", "https://x.test"))
    FakeLLM(outage, outage, outage, outage).install(monkeypatch)
    report = discover(pool.db, pool.settings, pool.profile, today=DAY, gate_dir=pool.gate_dir, themes_path=pool.themes)
    assert report["drafts"]["source"] == "embedding" and report["drafts"]["failed"] == 1
    assert report["drafts"]["calls"] == 1
    (group,) = report["emerging"]
    assert group["name"] is None and sorted(card["ref"] for card in group["cards"]) == sorted(refs["b2"])
    assert group["near_topics"] == [] and report["topic_health"] == []
    assert "drafts" not in json.loads(pool.themes.read_text())

    # Without a model there is no call either.
    no_model = replace(pool.settings, llm=replace(pool.settings.llm, model=None))
    assert discover(pool.db, no_model, pool.profile, today=DAY, gate_dir=pool.gate_dir,
                    themes_path=pool.themes)["drafts"]["calls"] == 0


def test_the_card_page_shows_cached_themes_or_embedding_groups_without_an_llm(pool, monkeypatch):
    refs = _engaged(pool)
    assert emerging_summary(pool.db, pool.profile, pool.themes) == {
        "map": {"built_on": DAY.isoformat()}, "source": "embedding", "emerging": [], "other": 4,
    }
    FakeLLM({"themes": [_theme(refs["b2"], relation="broaden_topic", related="t_beta")]}).install(monkeypatch)
    discover(pool.db, pool.settings, pool.profile, today=DAY, gate_dir=pool.gate_dir, themes_path=pool.themes)

    monkeypatch.setattr("paperglean.emerging.draft_themes", lambda *_: pytest.fail("the card page called the LLM"))
    monkeypatch.setattr(type(pool.db), "embedding_vectors", lambda *_: pytest.fail("loaded every pool vector"))
    summary = emerging_summary(pool.db, pool.profile, pool.themes)
    assert summary["source"] == "llm" and summary["other"] == 1
    (theme,) = summary["emerging"]
    assert theme["name"] == "Single-cell perturbation response prediction"
    assert (theme["relation"], theme["related_topic"]) == ("broaden_topic", "Topic Beta")
    assert [card["ref"] for card in theme["cards"]] == refs["b2"]

    # A new candidate changes the situation: the page groups the cards with the stored calibration.
    pool.card("b3", interest=5)
    summary = emerging_summary(pool.db, pool.profile, pool.themes)
    assert summary["source"] == "embedding" and summary["other"] == 0
    assert [len(entry["cards"]) for entry in summary["emerging"]] == [3, 2]
    assert all(entry["name"] is None for entry in summary["emerging"])


def test_discover_prints_themes_groups_health_and_other_cards(pool, monkeypatch, capsys):
    refs = _engaged(pool)
    _write_gate(pool.gate_dir, [0.0] * DIM)
    FakeLLM({"themes": [_theme(refs["b2"], relation="part_of_topic", related="t_beta")]}).install(monkeypatch)
    report = discover(pool.db, pool.settings, pool.profile, today=DAY, gate_dir=pool.gate_dir, themes_path=pool.themes)
    print_discover(report)
    text = capsys.readouterr().out
    lines = text.splitlines()
    assert lines[0] == "Theme: Single-cell perturbation response prediction  [uncovered part of Topic Beta; 3 cards]"
    assert lines[1] == "  Predicting how cells respond to genetic or chemical perturbations."
    assert lines[2].startswith("  Why: ")
    assert f"  {refs['b2'][2]}  deep-marked  " in text and f"  {refs['b2'][0]}  Interest 5  " in text
    assert "  Cohesion: mean cosine 1.00, above " in text
    assert re.search(r"\n  Preview \(gate from 3 papers, rough\): \d+ pool papers score 0\.5 or more, "
                     r"3 of them feed papers from the last 7 days\n", text)
    assert text.count("  seed candidate  ") == 3
    assert "Topic health: Topic Alpha: seeds_poorly_recovered (median seed rank 80)" in text
    assert f"Other engaged: {refs['b3'][0]}  Interest 4  " in text

    report["emerging"] = [{**report["emerging"][0], "name": None, "relation": None, "related_topic": None,
                           "description": None, "reason": None, "near_topics": []}]
    report["topic_health"] = report["other_liked"] = []
    print_discover(report)
    assert capsys.readouterr().out.startswith("Group (no LLM draft): ")
    print_discover({**report, "emerging": []})
    assert "No emerging interests yet" in capsys.readouterr().out
