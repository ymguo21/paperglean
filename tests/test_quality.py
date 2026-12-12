"""Quality: the 1-5 sub-score rubric, Quality composed in code, its calibration, deep-read scores and their uses."""

import json
import sqlite3
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from paperglean.attributes import RunContext, load_attributes
from paperglean.cards import read_cards
from paperglean.cli import main
from paperglean.config import ConfigError, load_settings
from paperglean.daily import _record_screening, run_daily
from paperglean.feedback import write_feedback
from paperglean.llm import LLMResult, Usage
from paperglean.llm import registry as backends
from paperglean.models import Bucket, Candidate, Extraction, ExtractionMethod, Paper, Screening, SourceRecord, Status
from paperglean.models import Path as QueuePath
from paperglean.paths import user_paths
from paperglean.plugin import Rubric
from paperglean.profile import InterestQuota, load_profile
from paperglean.quality import (
    ScreenedQuality,
    load_calibration,
    paper_qualities,
    record_deep_read_score,
    update_calibration,
)
from paperglean.quality.calibrate import MAX_SLOPE, MIN_SLOPE, NEUTRAL, Calibration, Observation, fit
from paperglean.quality.compose import compose
from paperglean.quality.settings import DEFAULT_QUALITY
from paperglean.review import quality_review
from paperglean.screen import rubrics
from paperglean.screen.llm import ScreeningError, screen_paper
from paperglean.screen.settings import ScreeningSettings
from paperglean.store.db import Database
from paperglean.store.feedback import CardNotFound
from paperglean.store.migrations import migrate, schema_snapshot, schema_version
from paperglean.store.migrations.database import DATABASE, QUALITY_VERSION

FIXTURES = Path(__file__).parent / "fixtures"
DAY = date(2026, 11, 21)


def _output(name: str = "matched") -> dict:
    return json.loads((FIXTURES / "screen" / f"{name}.json").read_text())


def _rated(originality=4, significance=4, soundness="no_concerns", presentation="high", prefer=(), avoid=()):
    output = _output()
    quality = output["quality"]
    quality["originality"]["rating"] = originality
    quality["significance"]["rating"] = significance
    quality["soundness"]["rating"] = soundness
    quality["presentation"]["rating"] = presentation
    quality["preferences"] = {"prefer": list(prefer), "avoid": list(avoid)}
    return output


# Composition


@pytest.mark.parametrize(("ratings", "expected"), [
    ({}, 4.0),
    ({"originality": 5, "significance": 2}, 3.5),
    ({"originality": 1, "significance": 1}, 1.0),
    ({"soundness": "minor_concerns"}, 3.5),
    ({"presentation": "low"}, 3.5),
    ({"presentation": "medium"}, 4.0),
    ({"prefer": ["Explanatory principles"]}, 4.5),
    ({"avoid": ["Routine benchmark comparisons"]}, 3.5),
    ({"prefer": ["Explanatory principles"], "avoid": ["Routine benchmark comparisons"]}, 4.0),
    ({"originality": 5, "significance": 5, "prefer": ["Explanatory principles"]}, 5.0),
    ({"originality": 1, "significance": 1, "soundness": "minor_concerns", "avoid": ["x"]}, 1.0),
])
def test_quality_is_composed_from_the_sub_scores(ratings, expected):
    composition = compose(_rated(**ratings))
    assert composition.value == expected and not composition.capped and not composition.legacy


def test_weights_and_points_come_from_settings():
    settings = replace(DEFAULT_QUALITY, originality=1.0, significance=3.0, preference=0.0, minor_concerns=1.0)
    assert compose(_rated(originality=5, significance=1), settings).value == 2.0
    assert compose(_rated(prefer=["Explanatory principles"]), settings).value == 4.0
    assert compose(_rated(soundness="minor_concerns"), settings).value == 3.0


@pytest.mark.parametrize(("originality", "significance", "expected", "capped"), [
    (5, 5, 2.0, True), (3, 2, 2.0, True), (2, 2, 2.0, False), (1, 2, 1.5, False),
])
def test_major_concerns_cap_quality_at_two(originality, significance, expected, capped):
    composition = compose(_rated(originality, significance, soundness="major_concerns"))
    assert (composition.value, composition.capped) == (expected, capped)


@pytest.mark.parametrize("rating", [0, 6, "high", 3.5, None])
def test_ratings_outside_the_scale_are_refused(rating):
    with pytest.raises(ValueError, match="originality"):
        compose(_rated(originality=rating))


def test_sub_scores_for_the_card():
    assert compose(_rated(avoid=["x"])).subscores() == {
        "originality": 4, "significance": 4, "soundness": "no_concerns", "presentation": "high", "preference": -1,
    }
    assert compose(_output("legacy_matched")).subscores() is None


# The old format


@pytest.mark.parametrize(("score", "soundness", "expected", "capped"), [
    (4, "no_concerns", 4.0, False), (3, "minor_concerns", 3.0, False), (5, "major_concerns", 2.0, True),
    (1, "major_concerns", 1.0, False),
])
def test_old_format_screenings_keep_their_score_as_quality(score, soundness, expected, capped):
    output = _output("legacy_matched")
    output["quality"]["score"] = score
    output["quality"]["soundness"]["rating"] = soundness
    composition = compose(output)
    assert (composition.value, composition.capped, composition.legacy) == (expected, capped, True)


def test_old_format_screenings_get_a_quality_value_like_new_ones():
    with Database(":memory:") as db:
        legacy, new = _paper(db, "Old"), _paper(db, "New")
        _screen(db, legacy, _output("legacy_matched"), quality=4)
        _screen(db, new, _rated(5, 3))
        assert paper_qualities(db, DEFAULT_QUALITY, [legacy, new, 999]) == {legacy: 4.0, new: 4.0}


# The rubric and its schema


@pytest.fixture
def fake_llm(monkeypatch):
    holder = {}

    class Backend:
        def __init__(self, answers):
            self.answers, self.requests = iter(answers), []

        def complete(self, request):
            self.requests.append(request)
            return LLMResult(next(self.answers), Usage(10, 0, 3))

        def close(self):
            pass

    def register(answers):
        holder["client"] = Backend(answers)
        if backends.get("fake_quality") is None:
            backends.register(backends.LLMBackend(name="fake_quality", factory=lambda ctx: holder["client"],
                                                  needs_api_key=False))
        return holder["client"]

    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = load_settings()
    settings = replace(settings, llm=replace(settings.llm, backend="fake_quality"))
    profile = load_profile(FIXTURES / "profile_with_seeds.yaml", settings.gate)
    paper = Paper(
        id=1, norm_title="x", first_seen_at="", updated_at="", status=Status.EMBEDDED, title="Paired prompts",
        abstract="The abstract.", authors=(), bucket=Bucket.ARXIV, paper_date=DAY, url="https://example.test/paper",
    )
    extraction = Extraction(paper_id=1, method=ExtractionMethod.HTML, outline=("Introduction",), intro="Intro.")
    return register, paper, extraction, profile, settings


def test_the_rubric_asks_for_sub_scores_and_no_total(fake_llm):
    register, paper, extraction, profile, settings = fake_llm
    client = register([_rated(5, 2, soundness="major_concerns")])
    screening = screen_paper(paper, extraction, profile, settings)
    request = client.requests[0]
    quality = request.schema["properties"]["quality"]
    assert "score" not in quality["properties"] and "preferences" in quality["required"]
    assert "Do not compute a total score." in request.instructions
    assert "  - 5: a new lens, result" in request.instructions and "# Scoring" not in request.instructions
    assert screening.score_capped and compose(screening.output).value == 2.0


def test_matched_preferences_are_kept_as_the_profile_writes_them(fake_llm, caplog):
    register, paper, extraction, profile, settings = fake_llm
    register([_rated(prefer=["  explanatory   principles", "Invented preference"], avoid=[])])
    screening = screen_paper(paper, extraction, profile, settings)
    assert screening.output["quality"]["preferences"] == {"prefer": ["Explanatory principles"], "avoid": []}
    assert "matched an unknown prefer preference" in caplog.text
    assert compose(screening.output).value == 4.5


def test_an_old_format_answer_is_refused_by_the_new_schema(fake_llm):
    register, paper, extraction, profile, settings = fake_llm
    settings = replace(settings, llm=replace(settings.llm, invalid_output_retries=0))
    register([_output("legacy_matched")])
    with pytest.raises(ScreeningError, match="ValidationError"):
        screen_paper(paper, extraction, profile, settings)


def test_a_plugin_rubric_in_the_old_format_still_registers_and_screens(fake_llm):
    """A rubric written before the sub-scores, whose model still gives `quality.score`, keeps working."""
    register, paper, extraction, profile, settings = fake_llm
    schema = json.loads((FIXTURES / "screen" / "schema_v1.json").read_text())
    template = "Rate it.\n{profile choices}\n{contribution types}\n"
    own = replace(rubrics.get("ml").profiles[0], id="old_ml", rubric="old_style")
    rubrics.register_rubric(Rubric(name="old_style", template=template, schema=schema, profiles=(own,)))
    output = {**_output("legacy_matched"), "profile": "old_ml"}
    output["quality"]["soundness"]["rating"] = "major_concerns"
    register([output])
    settings = replace(settings, screening=ScreeningSettings(rubric="old_style"))
    screening = screen_paper(paper, extraction, profile, settings)
    assert screening.score_capped and compose(screening.output).value == 2.0

    broken = json.loads(json.dumps(schema))
    del broken["properties"]["quality"]["properties"]["score"]
    broken["properties"]["quality"]["required"].remove("score")
    with pytest.raises(ValueError, match=r"schema must require quality\.preferences\.prefer"):
        rubrics.register_rubric(Rubric(name="neither", template=template, schema=broken,
                                       profiles=(replace(own, id="neither_ml", rubric="neither"),)))
    broken["properties"]["quality"]["properties"]["preferences"] = {
        "type": "object", "required": ["prefer", "avoid"],
        "properties": {"prefer": {"type": "array"}, "avoid": {"type": "array"}},
    }
    broken["properties"]["quality"]["required"].append("preferences")
    with pytest.raises(ValueError, match=r"quality\.originality\.rating must be an integer scale from 1 to 5"):
        rubrics.register_rubric(Rubric(name="neither", template=template, schema=broken,
                                       profiles=(replace(own, id="neither_ml", rubric="neither"),)))


def test_a_plugin_rubric_with_the_old_card_text_still_registers_and_is_read_under_the_new_names(fake_llm):
    """A rubric written before the card text was renamed outputs `summary.problem` and `summary.contribution`."""
    register, paper, extraction, profile, settings = fake_llm
    schema = json.loads((FIXTURES / "screen" / "schema_v2.json").read_text())
    template = "Rate it.\n{profile choices}\n{contribution types}\n"
    own = replace(rubrics.get("ml").profiles[0], id="old_text_ml", rubric="old_text")
    rubrics.register_rubric(Rubric(name="old_text", template=template, schema=schema, profiles=(own,)))
    output = {**_output(), "profile": "old_text_ml"}
    text = output["summary"]
    output["summary"] = {
        "problem": text["background"], "idea": text["idea"], "contribution": text["result"], "gist": text["gist"],
    }
    register([output])
    screening = screen_paper(paper, extraction, profile, replace(settings, screening=ScreeningSettings(rubric="old_text")))
    assert rubrics.card_text(screening.output["summary"]) == {
        "gist": text["gist"], "background": text["background"], "idea": text["idea"], "result": text["result"],
    }

    broken = json.loads(json.dumps(schema))
    del broken["properties"]["summary"]["properties"]["contribution"]
    broken["properties"]["summary"]["required"].remove("contribution")
    with pytest.raises(ValueError, match=r"schema must require summary\.background"):
        rubrics.register_rubric(Rubric(name="half_old", template=template, schema=broken,
                                       profiles=(replace(own, id="half_old_ml", rubric="half_old"),)))


def test_contribution_profiles_from_plugins_need_no_change():
    """Their guidance says high, medium or low; the rubric maps those words onto the 1-5 scale."""
    text = (rubrics.get("ml").template)
    assert "high means 4 or 5, medium means 3, and low means 1 or 2" in text
    assert "the profile's calibration line says what 4 means" in text


# Calibration


def _observations(pairs, weight=1.0, source="card"):
    return [Observation(composed=composed, score=score, weight=weight, source=source) for composed, score in pairs]


def test_no_scores_leave_quality_at_the_composed_value():
    calibration = fit([], 10)
    assert (calibration.offset, calibration.slope) == (0.0, 1.0)
    assert [calibration.apply(value) for value in (1.0, 2.5, 4.0, 5.0)] == [1.0, 2.5, 4.0, 5.0]
    assert NEUTRAL.apply(3.5) == 3.5


def test_a_handful_of_scores_moves_quality_only_a_little():
    few = fit(_observations([(3.0, 4.0)] * 3), 10)
    assert 3.0 < few.apply(3.0) < 3.3


def test_many_scores_move_quality_most_of_the_way():
    many = fit(_observations([(3.0, 4.0), (4.0, 5.0), (2.0, 3.0)] * 40), 10)
    assert many.apply(3.0) == pytest.approx(3.92, abs=0.05)
    assert many.apply(4.0) == pytest.approx(4.92, abs=0.05)


def test_deep_read_scores_weigh_more_than_card_ratings():
    cards = fit(_observations([(3.0, 4.0)] * 3), 10)
    deep = fit(_observations([(3.0, 4.0)] * 3, weight=2.0, source="deep_read"), 10)
    assert deep.apply(3.0) > cards.apply(3.0)
    assert (deep.card_scores, deep.deep_read_scores) == (0, 3)


@pytest.mark.parametrize("pairs", [
    [(1.0, 5.0), (5.0, 1.0)] * 50,  # the reader disagrees in reverse
    [(2.0, 1.0), (4.0, 5.0)] * 200,  # the reader spreads the scale
    [(3.0, 3.0)] * 5,
    [(1.5, 4.0), (2.0, 2.0), (4.5, 2.0), (3.0, 5.0)] * 7,
])
def test_calibrated_quality_rises_with_the_composed_value(pairs):
    calibration = fit(_observations(pairs), 10)
    assert MIN_SLOPE <= calibration.slope <= MAX_SLOPE
    grid = [1 + step / 10 for step in range(41)]
    values = [calibration.apply(value) for value in grid]
    assert values == sorted(values) and all(1 <= value <= 5 for value in values)
    assert values[-1] > values[0]


def test_unscored_papers_with_similar_sub_scores_get_similar_corrections():
    calibration = fit(_observations([(4.0, 3.0)] * 30 + [(2.0, 2.0)] * 30), 10)
    # Scored papers sat at 4.0; an unscored paper composed at 4.0 or 4.5 moves down like them.
    assert calibration.apply(4.0) < 3.7 and calibration.apply(4.5) < 4.2
    assert abs(calibration.apply(2.0) - 2.0) < 0.3


def test_calibration_round_trips_and_ignores_an_unknown_method():
    calibration = fit(_observations([(3.0, 4.0)] * 5), 10)
    assert Calibration.from_json(json.loads(json.dumps(calibration.to_json()))) == calibration
    assert Calibration.from_json({"method": "pairwise", "offset": 3}) == NEUTRAL
    assert Calibration.from_json(None) == NEUTRAL


# Storage, the daily update and the attribute


def _paper(db, title):
    return db.upsert_paper(SourceRecord(
        title=title, abstract="A", authors=(), paper_date=DAY, bucket=Bucket.ARXIV, source="fixture",
        source_id=title, url=f"https://example.test/{title}",
    ))


_CARDS = {}


def _screen(db, paper_id, output, *, quality=None, card=False, path="interest"):
    card_no = None
    if card:
        _CARDS[id(db)] = card_no = _CARDS.get(id(db), 0) + 1
    db.insert_screening(
        paper_id=paper_id, run_date=DAY, path=path, queue=f"{path}.arxiv", queue_topic="t_icl", queue_pos=1,
        gate_score=None, gate_topic_id=None, llm_model="m", profile_hash="h", output=output,
        quality=compose(output).value if quality is None else quality, score_capped=False, topic_id="t_icl",
        suggested_topic=None, passed=True, reject_reason=None, tokens_in=0, tokens_cached=0, tokens_out=0,
        selection=None,
    )
    if card_no is not None:
        db.set_card_number(paper_id, card_no)
    return f"{DAY}/{card_no}" if card_no else None


def test_the_daily_update_fits_and_stores_the_calibration_from_the_readers_scores():
    with Database(":memory:") as db:
        assert load_calibration(db) == NEUTRAL
        refs = []
        for index in range(12):
            paper_id = _paper(db, f"Paper {index}")
            refs.append(_screen(db, paper_id, _rated(3, 3), card=True))
        for ref in refs[:8]:
            write_feedback(db, ref, quality=5)
        record_deep_read_score(db, refs[8], 5)
        # A deep-read score replaces the card's rating of the same paper.
        write_feedback(db, refs[0], quality=5)
        record_deep_read_score(db, refs[0], 5, source="reader")
        model = update_calibration(db, DEFAULT_QUALITY)
        assert (model["card_scores"], model["deep_read_scores"], model["weight"]) == (7, 2, 11.0)
        assert model["method"] == "linear_shrinkage" and model["offset"] > 0.5
        calibration = load_calibration(db)
        unscored = _paper(db, "Unscored")
        _screen(db, unscored, _rated(3, 3))
        assert paper_qualities(db, DEFAULT_QUALITY, [unscored]) == {unscored: calibration.apply(3.0)}
        assert calibration.apply(3.0) > 3.5


def test_load_attributes_uses_the_quality_module(isolated_home):
    settings = load_settings(credentials=False)
    attributes = load_attributes(settings)
    assert isinstance(attributes.quality, ScreenedQuality) and attributes.quality.name == "quality"
    with Database(":memory:") as db:
        scored, unscored = _paper(db, "Scored"), _paper(db, "Unscored")
        ref = _screen(db, scored, _rated(4, 4), card=True)
        _screen(db, unscored, _rated(5, 4, soundness="minor_concerns"))
        write_feedback(db, ref, quality=2)
        ctx = RunContext(db=db, settings=settings, profile=None, run_date=DAY)
        before = attributes.quality.values(ctx, "t_icl", [unscored, scored, 999])
        assert before == {unscored: 4.0, scored: 4.0}
        statistics = attributes.quality.update(ctx)
        assert json.loads(json.dumps(statistics)) == statistics and statistics["card_scores"] == 1
        after = attributes.quality.values(ctx, "t_icl", [unscored])
        assert after[unscored] < 4.0


def test_quality_settings_are_validated(isolated_home):
    settings = load_settings(credentials=False)
    assert settings.quality == DEFAULT_QUALITY
    for text, match in (
        ("quality: {weights: {originality: 0, significance: 0}}", r"quality\.weights needs a positive weight"),
        ("quality: {preference: 3}", r"quality\.preference must be between 0 and 2"),
        ("quality: {calibration: {prior_weight: 0}}", r"quality\.calibration\.prior_weight"),
        ("quality: {cap: 3}", r"quality contains unknown parameters: cap"),
    ):
        (isolated_home / "alice" / "settings.yaml").write_text(text + "\n")
        with pytest.raises(ConfigError, match=match):
            load_settings(credentials=False)
    (isolated_home / "alice" / "settings.yaml").write_text("quality: {preference: 0}\n")
    assert load_settings(credentials=False).quality.preference == 0


# The deep-read score record


def test_deep_read_scores_are_recorded_and_replaced():
    with Database(":memory:") as db:
        ref = _screen(db, _paper(db, "Read"), _rated(), card=True)
        first = record_deep_read_score(db, ref, 4, reason="A solid  result.\nWith a gap.")
        assert (first["score"], first["source"], first["reason"], first["previous"]) == (
            4, "agent", "A solid result. With a gap.", None,
        )
        second = record_deep_read_score(db, ref, 3)
        assert second["score"] == 3 and second["previous"]["score"] == 4 and second["replaced"]
        reader = record_deep_read_score(db, ref, 5, source="reader")
        assert (reader["score"], reader["source"]) == (5, "reader")
        # The agent never overrides the reader's own score; the reader may change it again.
        kept = record_deep_read_score(db, ref, 2)
        assert (kept["score"], kept["source"], kept["replaced"]) == (5, "reader", False)
        assert record_deep_read_score(db, ref, 4, source="reader")["score"] == 4
        with pytest.raises(ValueError, match="integer from 1 to 5"):
            record_deep_read_score(db, ref, 6)
        with pytest.raises(ValueError, match="source"):
            record_deep_read_score(db, ref, 3, source="model")
        with pytest.raises(CardNotFound):
            record_deep_read_score(db, f"{DAY}/9", 3)
        with pytest.raises(sqlite3.IntegrityError):
            db.set_deep_read_score(db.card_paper_id(ref), score=0, source="agent", reason=None, now="t")


def test_deep_read_score_command(isolated_home, capsys):
    user_paths().profile.write_text((FIXTURES / "profile_with_seeds.yaml").read_text())
    with Database(user_paths().db) as db:
        ref = _screen(db, _paper(db, "Read"), _rated(), card=True)
    assert main(["deep-read", "score", ref, "4", "--reason", "Clear advance."]) == 0
    recorded = json.loads(capsys.readouterr().out)
    assert (recorded["ref"], recorded["score"], recorded["source"], recorded["reason"]) == (
        ref, 4, "agent", "Clear advance.",
    )
    assert main(["deep-read", "score", ref, "2", "--by", "reader"]) == 0
    assert json.loads(capsys.readouterr().out)["source"] == "reader"
    with pytest.raises(SystemExit):
        main(["deep-read", "score", ref, "7"])
    assert main(["deep-read", "score", f"{DAY}/5", "3"]) == 1
    assert "No card matches" in capsys.readouterr().err


# Migration


def test_a_version_2_database_gains_the_quality_tables_without_a_backup(tmp_path):
    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path, autocommit=True) as conn:
        migrate(conn, DATABASE, path, target=QUALITY_VERSION - 1)
        conn.execute("INSERT INTO papers (norm_title, title, abstract, authors_json, paper_date, first_seen_at, bucket, "
                     "url, status, updated_at) VALUES ('a', 'A', 'B', '[]', '2026-11-21', 't', 'arxiv', 'u', "
                     "'embedded', 't')")
    with Database(path) as db:
        assert db.schema_version == DATABASE.latest >= QUALITY_VERSION
        assert db.deep_read_score(1) is None and db.quality_calibration() is None
        migrated = schema_snapshot(db.conn)
    assert not list(tmp_path.glob("*.bak"))
    with Database(tmp_path / "fresh.sqlite3") as fresh:
        assert schema_snapshot(fresh.conn) == migrated
        assert schema_version(fresh.conn) == DATABASE.latest


# The Explore path's gate and the floor


def _explore_candidate(paper_id):
    return Candidate(
        paper_id=paper_id, run_date=DAY, path=QueuePath.EXPLORE, queue="explore.arxiv", queue_topic=None,
        queue_pos=1, gate_score=0.4, topic_scores={}, gate_model_version=None,
    )


def test_the_explore_gate_applies_the_floor_to_calibrated_quality_and_stores_the_composed_value():
    with Database(":memory:") as db:
        low, high, shifted = _paper(db, "Low"), _paper(db, "High"), _paper(db, "Shifted")
        for paper_id in (low, high, shifted):
            db.set_status(paper_id, Status.EMBEDDED)
        for paper_id, output, calibration in (
            (low, _rated(3, 2), NEUTRAL),
            (high, _rated(4, 3, soundness="major_concerns"), NEUTRAL),
            (shifted, _rated(3, 3), Calibration(offset=-0.6)),
        ):
            screening = Screening(paper_id=paper_id, llm_model="m", profile_hash="h", output=output)
            _record_screening(db, _explore_candidate(paper_id), screening, 3, DEFAULT_QUALITY, calibration)
        rows = {row["paper_id"]: dict(row) for row in db.conn.execute(
            "SELECT paper_id, quality, passed, reject_reason, score_capped FROM screenings",
        )}
        assert (rows[low]["quality"], rows[low]["reject_reason"]) == (2.5, "low_quality")
        assert (rows[high]["quality"], rows[high]["score_capped"], rows[high]["reject_reason"]) == (2, 1, "low_quality")
        # Composed at 3.0, calibrated to 2.4: under the floor, and stored as the screening composed it.
        assert (rows[shifted]["quality"], rows[shifted]["reject_reason"]) == (3, "low_quality")
        assert db.find_paper_by_title("Low").status == Status.REJECTED


def test_a_profile_floor_may_take_half_points(tmp_path):
    settings = load_settings(credentials=False, shared_only=True)
    raw = (FIXTURES / "profile_with_seeds.yaml").read_text()
    for value, ok in (("3.5", True), ("0.5", False), ("6", False)):
        path = tmp_path / "profile.yaml"
        path.write_text(raw + f"\ntau_q: {value}\n" if "tau_q" not in raw else raw.replace("tau_q: 3", f"tau_q: {value}"))
        if ok:
            assert load_profile(path, settings.gate).tau_q == 3.5
        else:
            with pytest.raises(ConfigError, match="tau_q"):
                load_profile(path, settings.gate)


# Quality review


def test_quality_review_reports_the_calibration_and_half_point_floors():
    settings = load_settings(credentials=False, shared_only=True)
    profile = load_profile(FIXTURES / "profile_with_seeds.yaml", settings.gate)
    with Database(":memory:") as db:
        ratings = ((5, 5, 5), (4, 4, 4), (2, 3, 2), (1, 2, 1), (3, 3, 4))
        refs = [
            _screen(db, _paper(db, f"P{index}"), _rated(originality, significance), card=True)
            for index, (originality, significance, _) in enumerate(ratings)
        ]
        for ref, (_, _, user) in zip(refs, ratings):
            write_feedback(db, ref, quality=user)
        record_deep_read_score(db, refs[4], 4)
        update_calibration(db, settings.quality)
        report = quality_review(db, settings, profile)
    assert report["calibration"]["card_scores"] == 4 and report["calibration"]["deep_read_scores"] == 1
    assert report["calibration"]["fitted_at"] is not None
    assert report["agreement"]["overall"]["count"] == 5
    assert report["agreement"]["deep_read_scores"]["count"] == 1
    assert set(report["tau_q"]["balanced_accuracy"]) == {1 + step / 2 for step in range(9)}
    assert report["tau_q"]["past_cards"]["published"] == 5


# A daily run


class _Embeddings:
    """Seeds and test papers at [1, 0], Members of the fixture's first topic; "Background ..." at [-1, 0]."""

    def embed(self, texts):
        return np.array([[-1.0, 0.0] if text.startswith("Background") else [1.0, 0.0] for text in texts])


def test_a_daily_run_floors_the_quality_module_and_refits_its_calibration(monkeypatch, tmp_path):
    """Through `load_attributes`, the Interest loop floors the composed Quality by the calibration each round
    refits."""
    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    loaded = load_profile(FIXTURES / "profile_with_seeds.yaml", settings.gate)
    topic = replace(loaded.active_topics[0], interest=InterestQuota(counts={"arxiv": 1}))
    profile = replace(loaded, topics=(topic,), paths={"interest": True, "explore": False},
                      quotas={"explore": {}}, tau_q=2.0)
    ratings = {"Paper strong": (5, 4), "Paper middle": (3, 3), "Paper weak": (2, 1)}

    def record(title, bucket=Bucket.ARXIV, **metadata):
        return SourceRecord(title=title, abstract="Abstract", authors=(), paper_date=DAY, bucket=bucket,
                            url="https://example.test/paper", source="fixture", source_id=title, **metadata)

    def screen(paper, _extraction, _profile, _settings):
        return Screening(paper_id=paper.id, llm_model="offline", profile_hash=profile.hash,
                         output=_rated(*ratings[paper.title]))

    monkeypatch.setattr("paperglean.daily.resolve_seed", lambda ref, **_: record(ref.partition(":")[2].strip()))
    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr("paperglean.daily.extract_paper", lambda _db, _http, _settings, paper_id, **_: Extraction(
        paper_id=paper_id, method=ExtractionMethod.HTML, outline=("Intro",), intro="Intro", conclusion="End"))
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    with Database(tmp_path / "db.sqlite") as db:
        for title in ratings:
            db.upsert_paper(record(title))
        for number in range(20):
            db.upsert_paper(record(f"Background {number}", Bucket.CONFERENCE, venue="Unlisted venue"))
        stats = run_daily(db, settings, profile, _Embeddings(), DAY, gate_dir=tmp_path / "gate")
        assert stats["attributes"]["quality"]["method"] == "linear_shrinkage"
        assert stats["attributes"]["quality"]["card_scores"] == 0
        card, = read_cards(db, profile, DAY)["cards"]
        # Identical papers: the loop takes the lowest paper id first.
        assert card["title"] == "Paper strong" and card["why"]["method"] == "coverage"
        assert card["quality"] == 4.5 and card["quality_scores"]["originality"] == 5

        # The reader thinks much less of it: the next round's calibration lowers every composed value.
        write_feedback(db, card["ref"], read=True, quality=1)
        extra = run_daily(db, settings, profile, _Embeddings(), DAY, extra=True, gate_dir=tmp_path / "gate")
        assert extra["attributes"]["quality"]["card_scores"] == 1
        calibration = load_calibration(db)
        cards = read_cards(db, profile, DAY)["cards"]
        assert [item["title"] for item in cards] == ["Paper strong", "Paper middle"]
        assert profile.tau_q <= calibration.apply(3.0) < 3.0
        # The weak paper falls under the floor once calibrated: screened, but not a card.
        assert calibration.apply(1.5) < profile.tau_q
        last = run_daily(db, settings, profile, _Embeddings(), DAY, extra=True, gate_dir=tmp_path / "gate")
        assert last["topics"]["t_icl"]["excluded"] == {"below_floor": 1} and last["topics"]["t_icl"]["cards"] == 0
        assert last["topics"]["t_icl"]["empty"] == {"interest.arxiv/t_icl": {"missing": 1, "reason": "ran_out"}}
        assert len(read_cards(db, profile, DAY)["cards"]) == 2
