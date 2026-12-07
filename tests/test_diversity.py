"""Diversity labels: the first table from one call, assignment against it, merge-only upkeep and the audit."""

import json
import sqlite3
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from paperglean.attributes import Label, NoLabels, RunContext, load_attributes
from paperglean.cards import read_cards
from paperglean.cli import main
from paperglean.config import load_settings
from paperglean.daily import run_daily
from paperglean.diversity import (
    DiversityLabels,
    audit_report,
    diversity_status,
    label_report,
    topic_labels,
    update_diversity,
    upkeep_due,
)
from paperglean.diversity_prompts import check_assignment, check_first_table, check_upkeep
from paperglean.llm import LLMError, LLMResult, Usage
from paperglean.llm import registry as backends
from paperglean.models import Bucket, Extraction, ExtractionMethod, Screening, SourceRecord
from paperglean.profile import load_profile
from paperglean.store.db import Database
from paperglean.store.migrations.database import DATABASE

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "tests/fixtures/gate/profile.yaml"
DAY = date(2026, 11, 21)


class FakeBackend:
    """Answer each call with the next scripted reply: a dict, a function of the request, or an exception."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        assert self.answers, "unexpected LLM call"
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return LLMResult(answer(request) if callable(answer) else answer, Usage(100, 60, 10))

    def close(self):
        pass


@pytest.fixture
def llm(monkeypatch):
    holder = {}
    if backends.get("fake_llm") is None:
        backends.register(backends.LLMBackend(name="fake_llm", factory=lambda ctx: holder["client"],
                                              needs_api_key=False))

    def script(*answers):
        holder["client"] = FakeBackend(answers)
        return holder["client"]

    monkeypatch.setenv("LLM_MODEL", "offline-model")
    return script


def _settings(**diversity):
    settings = load_settings()
    return replace(settings, llm=replace(settings.llm, backend="fake_llm"),
                   diversity=replace(settings.diversity, **diversity))


@pytest.fixture
def db():
    with Database(":memory:") as database:
        yield database


@pytest.fixture
def profile():
    return load_profile(PROFILE, load_settings(credentials=False).gate)


def _paper(db, number, *, card=None, topic="t_alpha", day=None):
    """A screened paper with claim `claim <number>`; `card` publishes it as that card number of DAY."""
    paper_id = db.upsert_paper(SourceRecord(
        title=f"Paper {number}", abstract="Abstract", authors=(), paper_date=day or DAY - timedelta(days=100 - number),
        url=f"https://example.test/{number}", bucket=Bucket.ARXIV, source="fixture", source_id=str(number),
    ))
    db.insert_screening(
        paper_id=paper_id, run_date=DAY, path="interest", queue="interest.arxiv", queue_topic=topic, queue_pos=1,
        gate_score=None, gate_topic_id=None, llm_model="m", profile_hash="h",
        output={"quality": {"central_claim": f"claim {number}"}, "summary": {"gist": f"gist {number}"}}, quality=4,
        score_capped=False, topic_id=topic, suggested_topic=None, passed=True, reject_reason=None, tokens_in=0,
        tokens_cached=0, tokens_out=0, selection=None,
    )
    if card is not None:
        db.set_card_number(paper_id, card)
    return paper_id


def _reply(assignments, new=()):
    return {
        "assignments": [{"paper": paper, "label": label} for paper, label in assignments.items()],
        "new_labels": [{"key": key, "statement": f"Statement {key}.", "criterion": f"Criterion {key}."} for key in new],
    }


def _run(db, settings, profile, papers, day=DAY):
    return update_diversity(db, settings, profile, day, reserve={"t_alpha": papers}, cards={"t_alpha": []})


def _table_reply(*groups, examples=None):
    """A first-table reply: one label per group of paper keys, "Statement N<i>." for the i-th group."""
    return {"labels": [
        {"statement": f"Statement N{index}.", "criterion": f"Criterion N{index}.",
         "example": (examples or {}).get(index, group[0] if group else "P1"), "papers": list(group)}
        for index, group in enumerate(groups, 1)
    ]}


def _seed_table(db, llm, profile, papers):
    """Make the first table from `papers`, one label per paper; returns the label ids in date order of the papers."""
    llm(_table_reply(*([f"P{index}"] for index in range(1, len(papers) + 1))))
    _run(db, _settings(upkeep_days=0, audit_days=0), profile, papers)
    return [label.id for label in db.diversity_labels("t_alpha")]


# The first table


def test_the_first_table_comes_from_one_call_over_the_papers(db, llm, profile):
    papers = [_paper(db, number) for number in (3, 1, 2)]
    fake = llm(_table_reply(["P3"], ["P1", "P2"], examples={2: "P2"}))
    stats = _run(db, _settings(upkeep_days=0, audit_days=0), profile, papers)
    (request,) = fake.requests
    assert request.name == "diversity_first_table" and "Labels:" not in request.input
    assert request.input.index("claim 1") < request.input.index("claim 2") < request.input.index("claim 3")
    # Labels are stored in the order of their first paper, whatever order the reply gave them in.
    first, second = db.diversity_labels("t_alpha")
    assert (first.statement, first.criterion, first.example) == ("Statement N2.", "Criterion N2.", "claim 2")
    assert first.example_paper_id == papers[2] and second.example == "claim 3"
    assert db.diversity_assignments("t_alpha") == {papers[1]: first.id, papers[2]: first.id, papers[0]: second.id}
    assert {item["how"] for item in label_report(db, profile)[0]["labels"][0]["papers"]} == {"first_table"}
    assert stats["topics"]["t_alpha"].items() >= {"labelled": 3, "new_labels": 2, "labels": 2, "calls": 1,
                                                  "tokens_in": 100, "tokens_cached": 60, "tokens_out": 10}.items()


def test_a_topic_with_more_papers_than_the_limit_gets_its_table_from_the_newest(db, llm, profile):
    papers = [_paper(db, number) for number in (1, 2, 3, 4)]
    fake = llm(_table_reply(["P1", "P2"]), lambda request: _reply({"P1": "L1", "P2": "N1"}, ["N1"]))
    stats = _run(db, _settings(first_table_size=2, upkeep_days=0, audit_days=0), profile, papers)
    table, batch = (request.input for request in fake.requests)
    assert "claim 3" in table and "claim 4" in table and "claim 1" not in table
    assert "[L1] Statement N1." in batch and batch.index("claim 1") < batch.index("claim 2")
    labels = db.diversity_labels("t_alpha")
    assert [label.statement for label in labels] == ["Statement N1.", "Statement N1."]
    assert db.diversity_assignments("t_alpha") == {papers[2]: 1, papers[3]: 1, papers[0]: 1, papers[1]: 2}
    assert labels[1].example == "claim 2"
    assert stats["topics"]["t_alpha"].items() >= {"labelled": 4, "new_labels": 2, "calls": 2}.items()


@pytest.mark.parametrize("reply, problem", [
    (_table_reply(["P1"]), "exactly one label"),
    (_table_reply(["P1", "P2"], ["P2"]), "exactly one label"),
    (_table_reply(["P1", "P1", "P2"]), "exactly one label"),
    (_table_reply(["P1", "P3"]), "exactly one label"),
    (_table_reply(["P1"], []), "exactly one label"),
    (_table_reply(["P1", "P2"], examples={1: "P3"}), "example"),
    ({"labels": [{"statement": " ", "criterion": "c", "example": "P1", "papers": ["P1", "P2"]}]}, "empty statement"),
])
def test_a_first_table_reply_is_checked_strictly(reply, problem):
    with pytest.raises(ValueError, match=problem):
        check_first_table(reply, 2)


def test_an_invalid_first_table_is_retried_once_and_then_stores_nothing(db, llm, profile):
    papers = [_paper(db, 1), _paper(db, 2)]
    llm(_table_reply(["P1"]), _table_reply(["P1"], ["P2"]))
    assert _run(db, _settings(upkeep_days=0, audit_days=0), profile, papers)["topics"]["t_alpha"]["calls"] == 2
    assert len(db.diversity_labels("t_alpha")) == 2
    other = [_paper(db, 3)]
    with Database(":memory:") as empty:
        other = [_paper(empty, 1)]
        llm(_table_reply(["P2"]), _table_reply(["P2"]))
        entry = _run(empty, _settings(upkeep_days=0, audit_days=0), profile, other)["topics"]["t_alpha"]
        assert empty.diversity_labels("t_alpha", merged=True) == [] and empty.diversity_assignments("t_alpha") == {}
    assert entry["calls"] == 2 and entry["unlabelled"] == 1 and "exactly one label" in entry["failed"]


# Assignment against the table


def test_new_papers_are_assigned_against_the_table_in_a_fixed_order(db, llm, profile):
    labels = _seed_table(db, llm, profile, [_paper(db, 1), _paper(db, 2)])
    later = [_paper(db, number) for number in (3, 4, 5)]
    fake = llm(_reply({"P1": f"L{labels[1]}", "P2": f"L{labels[0]}"}), _reply({"P1": f"L{labels[0]}"}))
    stats = _run(db, _settings(batch_size=2, upkeep_days=0, audit_days=0), profile, later)
    first, second = (request.input for request in fake.requests)
    # The topic and its table come first, the same in every call; only the papers after it change.
    prefix = first[:first.index("New papers:")]
    assert second.startswith(prefix) and prefix.index(f"[L{labels[0]}]") < prefix.index(f"[L{labels[1]}]")
    assert "Topic: Topic Alpha" in prefix and "Example: claim 1" in prefix
    assert db.diversity_assignments("t_alpha").items() >= {
        later[0]: labels[1], later[1]: labels[0], later[2]: labels[0]}.items()
    assert stats["topics"]["t_alpha"]["new_labels"] == 0 and stats["topics"]["t_alpha"]["calls"] == 2


def test_a_proposed_new_label_is_adopted_at_once_and_can_be_shared(db, llm, profile):
    (label,) = _seed_table(db, llm, profile, [_paper(db, 1)])
    papers = [_paper(db, number) for number in (2, 3, 4)]
    fake = llm(_reply({"P1": "N1", "P2": f"L{label}", "P3": "N1"}, ["N1"]))
    stats = _run(db, _settings(upkeep_days=0, audit_days=0), profile, papers)
    assert len(fake.requests) == 1 and stats["topics"]["t_alpha"]["new_labels"] == 1
    new = db.diversity_labels("t_alpha")[-1]
    assert (new.statement, new.example, new.example_paper_id) == ("Statement N1.", "claim 2", papers[0])
    assert db.diversity_assignments("t_alpha") == {1: label, papers[0]: new.id, papers[1]: label, papers[2]: new.id}
    how = {item["paper_id"]: item["how"] for entry in label_report(db, profile)[0]["labels"] for item in entry["papers"]}
    assert how == {1: "first_table", papers[0]: "new", papers[1]: "assigned", papers[2]: "new"}


def test_a_labelled_paper_is_never_labelled_again(db, llm, profile):
    papers = [_paper(db, 1), _paper(db, 2)]
    _seed_table(db, llm, profile, papers)
    llm()  # any call fails the test
    assert _run(db, _settings(), profile, papers)["topics"]["t_alpha"]["calls"] == 0
    with pytest.raises(sqlite3.IntegrityError):
        db.assign_diversity_label("t_alpha", papers[0], db.diversity_labels("t_alpha")[1].id, how="assigned", day=DAY)


def test_an_outage_labels_nothing_and_skips_upkeep_and_the_audit(db, llm, profile):
    (label,) = _seed_table(db, llm, profile, [_paper(db, 1)])
    papers = [_paper(db, 2), _paper(db, 3)]
    llm(LLMError("down", transient=True))
    stats = _run(db, _settings(upkeep_days=1, audit_days=1), profile, papers, day=DAY + timedelta(days=9))
    entry = stats["topics"]["t_alpha"]
    assert db.diversity_assignments("t_alpha") == {1: label}
    assert entry["labelled"] == 0 and entry["unlabelled"] == 2 and entry["transient"] is True
    assert entry["calls"] == 1 and "audit" not in entry


# Strict validation


@pytest.mark.parametrize("reply, problem", [
    (_reply({"P1": "L1"}), "every paper"),
    (_reply({"P1": "L1", "P2": "L1", "P3": "L1"}), "every paper"),
    ({"assignments": [{"paper": "P1", "label": "L1"}, {"paper": "P1", "label": "L1"}], "new_labels": []},
     "every paper"),
    (_reply({"P1": "L9", "P2": "L1"}), "not sent or proposed"),
    (_reply({"P1": "N1", "P2": "N2"}, ["N1"]), "not sent or proposed"),
    (_reply({"P1": "L1", "P2": "L1"}, ["N1"]), "used by no paper"),
    (_reply({"P1": "X1", "P2": "X1"}, ["X1"]), "invalid new label key"),
    ({"assignments": [{"paper": "P1", "label": "N1"}, {"paper": "P2", "label": "N1"}],
      "new_labels": [{"key": "N1", "statement": "  ", "criterion": "c"}]}, "empty statement"),
])
def test_an_assignment_reply_is_checked_strictly(reply, problem):
    with pytest.raises(ValueError, match=problem):
        check_assignment(reply, 2, {1})


def test_an_invalid_reply_is_retried_once_and_then_labels_nothing(db, llm, profile):
    (label,) = _seed_table(db, llm, profile, [_paper(db, 1)])
    paper = _paper(db, 2)
    fake = llm(_reply({"P1": "L99"}), _reply({"P1": f"L{label}"}))
    assert _run(db, _settings(upkeep_days=0, audit_days=0), profile, [paper])["topics"]["t_alpha"]["calls"] == 2
    assert db.diversity_assignments("t_alpha")[paper] == label and len(fake.requests) == 2
    other = _paper(db, 3)
    llm({"assignments": []}, _reply({"P2": f"L{label}"}))
    entry = _run(db, _settings(upkeep_days=0, audit_days=0), profile, [other])["topics"]["t_alpha"]
    assert other not in db.diversity_assignments("t_alpha")
    assert entry["calls"] == 2 and entry["unlabelled"] == 1 and entry["transient"] is False
    assert "every paper exactly once" in entry["failed"]


# Upkeep: merges only


def test_upkeep_merges_a_pair_and_the_cards_shown_add_up(db, llm, profile):
    papers = [_paper(db, 1, card=1), _paper(db, 2, card=2), _paper(db, 3, card=3), _paper(db, 4)]
    first, second, third, _ = _seed_table(db, llm, profile, papers)
    settings = _settings(audit_days=0)
    assert not upkeep_due(db, settings, "t_alpha", DAY + timedelta(days=6))
    assert upkeep_due(db, settings, "t_alpha", DAY + timedelta(days=7))
    fake = llm({"merges": [{"label": f"L{first}", "same_as": f"L{third}"}]})
    stats = _run(db, settings, profile, [], day=DAY + timedelta(days=7))
    assert stats["topics"]["t_alpha"]["merges"] == 1 and "(1 papers)" in fake.requests[0].input
    # The newer label is merged into the older; texts and the papers' own labels are untouched.
    merged = {label.id: label for label in db.diversity_labels("t_alpha", merged=True)}
    assert merged[third].merged_into == first and merged[third].statement == "Statement N3."
    assert db.diversity_assignments("t_alpha")[papers[2]] == third
    state = topic_labels(db, settings, "t_alpha")
    assert state.label_of(papers[2]) == first and state.shown[first] == 2 and state.shown[second] == 1
    assert state.n(papers[0]) == 2 and state.n(999) == 0
    state.record_shown(papers[3])
    assert state.n(papers[3]) == 1
    # Nothing new since the last upkeep: not due again a week later.
    assert not upkeep_due(db, settings, "t_alpha", DAY + timedelta(days=14))
    assert label_report(db, profile)[0]["merged"] == [
        {"id": third, "statement": "Statement N3.", "into": first, "on": (DAY + timedelta(days=7)).isoformat()},
    ]


def test_an_upkeep_reply_is_checked_strictly():
    assert check_upkeep({"merges": [{"label": "L2", "same_as": "L1"}, {"label": "L3", "same_as": "L5"}]},
                        {1, 2, 3, 5}) == [(2, 1), (5, 3)]
    for merges in ([{"label": "L2", "same_as": "L2"}], [{"label": "L2", "same_as": "L9"}],
                   [{"label": "L1", "same_as": "L2"}, {"label": "L2", "same_as": "L3"}]):
        with pytest.raises(ValueError):
            check_upkeep({"merges": merges}, {1, 2, 3})


# The audit


def test_the_audit_relabels_a_sample_without_storing_and_records_the_share(db, llm, profile):
    papers = [_paper(db, number) for number in range(1, 5)]
    labels = _seed_table(db, llm, profile, papers)
    extra = _paper(db, 5)
    llm(_reply({"P1": f"L{labels[0]}"}))
    _run(db, _settings(upkeep_days=0, audit_days=0), profile, [extra])
    before = db.diversity_assignments("t_alpha")

    def answer(request):
        # Every paper but the one with claim 5 gets its own label back; that one is proposed a new label.
        text = request.input.split("New papers:")[1]
        lines = [line for line in text.splitlines() if line.startswith("[P")]
        choices = {}
        for line in lines:
            number = int(line.split("Main claim: claim ")[1].split()[0])
            choices[line[1:line.index("]")]] = "N1" if number == 5 else f"L{labels[number - 1]}"
        return _reply(choices, ["N1"] if "N1" in choices.values() else [])

    llm(answer)
    stats = _run(db, _settings(upkeep_days=0, audit_days=1, audit_sample=5), profile, [], day=DAY + timedelta(days=1))
    audit = stats["topics"]["t_alpha"]["audit"]
    assert (audit["sample"], audit["same"], audit["share"], audit["proposed_new"]) == (5, 4, 0.8, 1)
    # Four of the five are their label's example; the fifth is not and got another label.
    assert audit["share_without_examples"] == 0.0
    assert db.diversity_assignments("t_alpha") == before and len(db.diversity_labels("t_alpha")) == 4
    assert audit_report(db, profile)[0]["audits"] == [audit]
    assert diversity_status(db, profile)["t_alpha"] == {"labels": 4, "labelled_papers": 5, "last_audit": audit}
    # The next one is due a rhythm later.
    llm()
    assert "audit" not in _run(db, _settings(upkeep_days=0, audit_days=7), profile, [],
                               day=DAY + timedelta(days=7))["topics"]["t_alpha"]


# Switched off, and the attribute Select uses


def test_labelling_switched_off_makes_no_call_and_leaves_every_paper_unlabelled(db, llm, profile):
    papers = [_paper(db, 1, card=1)]
    _seed_table(db, llm, profile, papers)
    llm()
    settings = _settings(enabled=False)
    assert update_diversity(db, settings, profile, DAY, reserve={"t_alpha": [_paper(db, 2)]}) == {"enabled": False}
    state = topic_labels(db, settings, "t_alpha")
    assert state.label_of(papers[0]) is None and state.n(papers[0]) == 0
    assert isinstance(load_attributes(settings).diversity, NoLabels)
    assert isinstance(load_attributes(_settings()).diversity, DiversityLabels)


def test_the_attribute_labels_the_reserve_and_cards_of_the_run_context(db, llm, profile):
    cards = [_paper(db, 1, card=1), _paper(db, 2, card=2)]
    reserve = [_paper(db, 3), _paper(db, 4, topic="t_beta")]
    settings = _settings(upkeep_days=0, audit_days=0)
    diversity = load_attributes(settings).diversity
    fake = llm(_table_reply(["P1", "P2"], ["P3"]))
    ctx = RunContext(db=db, settings=settings, profile=profile, run_date=DAY,
                     reserve={"t_alpha": [reserve[0]], "t_beta": []}, cards={"t_alpha": cards, "t_beta": []})
    stats = diversity.update(ctx)
    assert json.loads(json.dumps(stats)) == stats and stats["llm"]["calls"] == 1 and len(fake.requests) == 1
    first, second = db.diversity_labels("t_alpha")
    assert diversity.labels(ctx, "t_alpha", [*cards, reserve[0], 999]) == {
        cards[0]: Label(first.id, "Statement N1."), cards[1]: Label(first.id, "Statement N1."),
        reserve[0]: Label(second.id, "Statement N2."),
    }
    assert diversity.shown(ctx, "t_alpha") == {first.id: 2}
    # Outside a daily run the cards come from the database.
    assert diversity.shown(replace(ctx, cards={}), "t_alpha") == {first.id: 2}
    assert diversity.estimate(ctx, "t_alpha", cards) == {}


def test_without_an_llm_the_run_is_skipped(db, profile, monkeypatch):
    settings = replace(load_settings(), llm=replace(load_settings().llm, model=None))
    assert "skipped" in update_diversity(db, settings, profile, DAY, reserve={"t_alpha": [_paper(db, 1)]})


def test_the_labels_command_lists_labels_and_audits(db, llm, profile, isolated_home, capsys):
    (isolated_home / "alice" / "profile.yaml").write_text(PROFILE.read_text())
    with Database(isolated_home / "alice" / "data" / "paperglean.sqlite3") as user_db:
        paper = _paper(user_db, 1, card=1)
        _seed_table(user_db, llm, profile, [paper])
    assert main(["labels", "list", "--topic", "t_alpha"]) == 0
    (topic,) = json.loads(capsys.readouterr().out)
    assert topic["labels"][0]["cards_shown"] == 1 and topic["labels"][0]["papers"][0]["card"] == f"{DAY}/1"
    assert main(["labels", "audit"]) == 0
    assert [entry["audits"] for entry in json.loads(capsys.readouterr().out)] == [[], []]


# Migration


def test_a_version_4_database_gains_the_label_tables(tmp_path):
    path = tmp_path / "old.sqlite3"
    with Database(path) as db:
        for table in ("diversity_checks", "diversity_papers", "diversity_labels"):
            db.conn.execute(f"DROP TABLE {table}")
        db.conn.execute("PRAGMA user_version = 4")
    with Database(path) as db:
        assert db.schema_version == DATABASE.latest
        assert db.diversity_labels("t") == [] and db.diversity_checks("t", "audit") == []
        names = {row[0] for row in db.conn.execute("SELECT name FROM sqlite_master WHERE name LIKE 'diversity%'")}
    assert names == {"diversity_labels", "diversity_papers", "diversity_checks", "diversity_labels_topic",
                     "diversity_papers_label", "diversity_checks_topic"}


# A daily run


class _Embeddings:
    """Every paper and seed at [1, 0], so the test papers are Members of the topic; "Background ..." at [-1, 0]."""

    def embed(self, texts):
        return np.array([[-1.0, 0.0] if text.startswith("Background") else [1.0, 0.0] for text in texts])


def _record(title, bucket=Bucket.ARXIV, **metadata):
    return SourceRecord(title=title, abstract="Abstract", authors=(), paper_date=DAY, url=f"https://example.test/{title}",
                        bucket=bucket, source="fixture", source_id=title, **metadata)


def test_a_daily_run_labels_and_selects_through_load_attributes(llm, monkeypatch, tmp_path):
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2),
                       llm=replace(settings.llm, backend="fake_llm"),
                       diversity=replace(settings.diversity, upkeep_days=0, audit_days=0))
    loaded = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = replace(loaded, topics=(loaded.active_topics[0],), paths={"interest": True, "explore": False},
                      quotas={"interest": {"arxiv": 2}, "explore": {}})
    topic_id = profile.active_topics[0].id
    output = json.loads((ROOT / "tests/fixtures/screen/matched.json").read_text())
    # Paper 0 scores highest; Papers 0 and 1 share a label, so the second card is Paper 2 despite its Quality.
    scores = {"Paper 0": 5, "Paper 1": 4, "Paper 2": 3}

    def screen(paper, _extraction, _profile, _settings):
        quality = {**output["quality"], "score": scores[paper.title], "central_claim": f"claim of {paper.title}"}
        return Screening(paper_id=paper.id, llm_model="offline", profile_hash=profile.hash,
                         output={**output, "quality": quality})

    def label(request):
        papers = [line for line in request.input.split("Papers:")[1].splitlines() if line.startswith("[P")]
        keys = [line[1:line.index("]")] for line in papers]
        second = [key for key, line in zip(keys, papers) if "Paper 2" in line]
        return _table_reply([key for key in keys if key not in second], second)

    monkeypatch.setattr("paperglean.daily.resolve_seed", lambda ref, **_: _record(ref.partition(":")[2].strip()))
    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr("paperglean.daily.extract_paper", lambda _db, _client, _settings, paper_id: Extraction(
        paper_id=paper_id, method=ExtractionMethod.HTML, intro="Intro"))
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    fake = llm(label)
    with Database(tmp_path / "db.sqlite") as db:
        for number in range(3):
            db.upsert_paper(_record(f"Paper {number}"))
        for number in range(20):
            db.upsert_paper(_record(f"Background {number}", Bucket.CONFERENCE, venue="Unlisted venue"))
        stats = run_daily(db, settings, profile, _Embeddings(), DAY, gate_dir=tmp_path / "gate")
        cards = read_cards(db, profile, DAY)["cards"]
        labels = {label.statement: label.id for label in db.diversity_labels(topic_id)}

    # One labelling call for the three papers read today, before Select; its usage counts in the run's.
    assert len(fake.requests) == 1
    entry = stats["attributes"]["diversity"]
    assert entry["topics"][topic_id]["labelled"] == 3 and entry["topics"][topic_id]["new_labels"] == 2
    assert entry["llm"]["calls"] == 1 and stats["llm"]["calls"] >= 1
    assert [card["title"] for card in cards] == ["Paper 0", "Paper 2"]
    assert [card["diversity"] for card in cards] == [
        {"label": "Statement N1.", "earlier": 0}, {"label": "Statement N2.", "earlier": 0},
    ]
    assert [card["why"]["select"]["factors"]["diversity"] for card in cards] == [1, 1]
    assert set(labels) == {"Statement N1.", "Statement N2."}
