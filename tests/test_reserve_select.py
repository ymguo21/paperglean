"""The Reserve, the read stage's choice of unread Members, and Select over the three attributes."""

import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest

from paperglean.attributes import Attributes, ConstantInterest, Diversity, Interest, Label, NoLabels, Quality
from paperglean.attributes import RunContext, ScreeningScore
from paperglean.config import load_settings
from paperglean.models import Bucket, SourceRecord, Status
from paperglean.pipeline import scoring
from paperglean.profile import load_profile
from paperglean.read import read_slots, reading_list, unread_members
from paperglean.select import RoundQuota
from paperglean.models import Path as QueuePath
from paperglean.select_cards import ALL_EXCLUDED, RAN_OUT, RESERVE_EMPTY, SlotNeed, select_topic, selection_record
from paperglean.store.db import Database

DAY = date(2026, 11, 21)
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = json.loads((ROOT / "tests/fixtures/screen/matched.json").read_text())
TOPIC = "t_icl"


@pytest.fixture
def context():
    settings = load_settings(credentials=False)
    loaded = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = replace(loaded, topics=(loaded.active_topics[0],), quotas={"interest": {"arxiv": 2, "jmlr": 1},
                                                                          "explore": {}})
    with Database(":memory:") as db:
        yield RunContext(db=db, settings=settings, profile=profile, run_date=DAY)


def _paper(db, title, *, bucket=Bucket.ARXIV, venue=None, day=DAY):
    paper_id = db.upsert_paper(SourceRecord(
        title=title, abstract="A", authors=(), paper_date=day, url="https://example.test/p", bucket=bucket,
        source="fixture", source_id=title, venue=venue,
    ))
    db.set_status(paper_id, Status.EMBEDDED)
    return paper_id


def _reserve(db, title, *, quality=4, venue="arxiv", negative=False, read_on=DAY):
    paper_id = _paper(db, title, bucket=Bucket.JOURNAL if venue == "jmlr" else Bucket.ARXIV,
                      venue="JMLR" if venue == "jmlr" else None)
    output = {**OUTPUT, "negative_hits": ["a constraint"] if negative else []}
    db.insert_screening(
        paper_id=paper_id, run_date=read_on, path="interest", queue=f"interest.{venue}", queue_topic=TOPIC,
        queue_pos=1, gate_score=0.8, gate_topic_id=TOPIC, llm_model="m", profile_hash="h", output=output,
        quality=quality, score_capped=False, topic_id=TOPIC, suggested_topic=None, passed=False, reject_reason=None,
        tokens_in=0, tokens_cached=0, tokens_out=0, selection=None,
    )
    db.add_to_reserve(paper_id, topic_id=TOPIC, venue=venue, membership=0.8, read_on=read_on)
    return paper_id


class Labels(Diversity):
    def __init__(self, labels, shown=None):
        self.by_paper, self.counts = labels, shown or {}

    def labels(self, ctx, topic_id, paper_ids):
        return {paper: Label(label, f"Label {label}") for paper, label in self.by_paper.items() if paper in paper_ids}

    def shown(self, ctx, topic_id):
        return dict(self.counts)


class Values(Quality, Interest):
    def __init__(self, values):
        self.by_paper = values

    def values(self, ctx, topic_id, paper_ids):
        return {paper: value for paper, value in self.by_paper.items() if paper in paper_ids}


def _select(ctx, attributes, slots, members=None):
    rows = ctx.db.reserve_rows(TOPIC)
    members = members if members is not None else {row["paper_id"]: 0.8 for row in rows}
    return select_topic(ctx, attributes, TOPIC, rows, members, slots)


ARXIV = SlotNeed("interest.arxiv/t_icl", "arxiv", 2)
JMLR = SlotNeed("interest.jmlr/t_icl", "jmlr", 1)


def test_the_neutral_attributes_select_by_quality_then_paper(context):
    db = context.db
    low, best, good, other = (_reserve(db, title, quality=q) for title, q in
                              (("Low", 3), ("Best", 5), ("Good", 4), ("Other", 4)))
    result = _select(context, Attributes(NoLabels(), ScreeningScore(), ConstantInterest()), [ARXIV])
    assert [pick.paper_id for pick in result.picks] == [best, good]
    assert [pick.position for pick in result.picks] == [1, 2]
    assert result.picks[0].factors == scoring.Factors(1.0, 1.0, pytest.approx(0.95))
    assert result.picks[1].score == pytest.approx(0.875 * 0.95)
    assert (result.reserve, result.eligible, result.empty) == (4, 4, {})
    assert {low, other}.isdisjoint(pick.paper_id for pick in result.picks)


def test_a_label_already_shown_halves_the_score_and_n_grows_across_slots(context):
    db = context.db
    first, twin, other, journal = (_reserve(db, title, venue=venue) for title, venue in
                                   (("First", "arxiv"), ("Twin", "arxiv"), ("Other", "arxiv"), ("Journal", "jmlr")))
    quality = Values({first: 5.0, twin: 5.0, other: 4.0, journal: 5.0})
    labels = Labels({first: 1, twin: 1, journal: 1, other: 2})
    result = _select(context, Attributes(labels, quality, ConstantInterest()), [ARXIV, JMLR])
    # First takes label 1 (n = 0); the journal paper and Twin share it, so both fall to 0.5; Other (0.875) wins the
    # second arXiv card; the journal slot then takes its only paper at n = 1.
    assert [(pick.paper_id, pick.earlier) for pick in result.picks] == [(first, 0), (other, 0), (journal, 1)]
    assert result.picks[2].factors.diversity == 0.5 and result.picks[2].slot == JMLR.slot
    # Cards shown before the run count too.
    shown = _select(context, Attributes(Labels({first: 1, twin: 1, other: 2, journal: 3}, {1: 2}), quality,
                                        ConstantInterest()), [ARXIV])
    assert [pick.paper_id for pick in shown.picks] == [other, first]
    assert shown.picks[1].earlier == 2 and shown.picks[1].factors.diversity == 0.25


def test_interest_breaks_ties_within_its_small_range(context):
    db = context.db
    plain, liked, unknown = (_reserve(db, title) for title in ("Plain", "Liked", "Unknown"))
    interest = Values({plain: 0.2, liked: 0.6})
    result = _select(context, Attributes(NoLabels(), ScreeningScore(), interest), [SlotNeed(ARXIV.slot, "arxiv", 3)])
    assert [pick.paper_id for pick in result.picks] == [liked, plain, unknown]
    # A paper the module leaves out counts as the Reserve's lowest value; the map is linear, not rescaled.
    assert result.picks[2].interest == 0.2 and result.picks[2].factors.interest == pytest.approx(0.92)
    assert result.picks[0].factors.interest == pytest.approx(0.96)


def test_exclusions_and_the_reasons_a_slot_stays_empty(context):
    db = context.db
    _reserve(db, "Below the floor", quality=2)
    _reserve(db, "Negative", negative=True)
    left_topic = _reserve(db, "No longer a Member")
    journal = _reserve(db, "Journal", venue="jmlr")
    members = {row["paper_id"]: 0.8 for row in db.reserve_rows(TOPIC) if row["paper_id"] != left_topic}
    slots = [ARXIV, JMLR, SlotNeed("interest.iclr/t_icl", "iclr", 1)]
    result = _select(context, Attributes(NoLabels(), ScreeningScore(), ConstantInterest()), slots, members)
    assert [pick.paper_id for pick in result.picks] == [journal]
    assert (result.reserve, result.eligible, result.excluded) == (3, 1, {"below_floor": 1, "negative": 1})
    assert result.empty == {
        ARXIV.slot: {"missing": 2, "reason": ALL_EXCLUDED, "excluded": {"below_floor": 1, "negative": 1}},
        "interest.iclr/t_icl": {"missing": 1, "reason": RESERVE_EMPTY},
    }
    # A slot that took every eligible paper and needs more ran out.
    more = _select(context, Attributes(NoLabels(), ScreeningScore(), ConstantInterest()),
                   [SlotNeed(JMLR.slot, "jmlr", 2)], members)
    assert more.empty == {JMLR.slot: {"missing": 1, "reason": RAN_OUT}}


def test_selecting_moves_the_screening_to_the_card_date(context):
    db = context.db
    paper_id = _reserve(db, "Read earlier", read_on=DAY - timedelta(days=3))
    [pick] = _select(context, Attributes(Labels({paper_id: 7}), ScreeningScore(), ConstantInterest()),
                     [SlotNeed(ARXIV.slot, "arxiv", 1)]).picks
    record = selection_record(pick, TOPIC, [])
    assert record["method"] == "select" and record["diversity"] == {"label_id": 7, "label": "Label 7", "earlier": 0}
    db.select_from_reserve(paper_id, day=DAY, queue_pos=1, selection=record)
    row = db.conn.execute("SELECT run_date, passed, selection_json FROM screenings WHERE paper_id = ?",
                          (paper_id,)).fetchone()
    assert (row["run_date"], row["passed"], json.loads(row["selection_json"])["score"]) == (DAY.isoformat(), 1, 0.8312)
    assert db.reserve_rows(TOPIC) == [] and db.selected_counts(DAY) == {(TOPIC, "arxiv"): 1}
    assert db.reserve_sizes() == {}


def test_unshown_reserve_rows_follow_their_paper_to_its_topic_now(context):
    db = context.db
    stays, moves, left = (_reserve(db, title) for title in ("Stays", "Moves", "Left"))
    assert db.rehome_reserve({stays: (TOPIC, 0.9), moves: ("t_other", 0.7)}) == 1
    assert {row["paper_id"]: row["topic_id"] for row in db.reserve_rows()} == {
        stays: TOPIC, moves: "t_other", left: TOPIC,
    }
    # Its Screening moves too, so once taken it is a card of its new topic.
    db.select_from_reserve(moves, day=DAY, queue_pos=1, selection={"method": "select"})
    db.set_card_number(moves, 1)
    assert db.topic_card_ids([TOPIC, "t_other"]) == {TOPIC: [], "t_other": [moves]}


def test_the_read_stage_reads_unread_members_at_quota_venues_newest_first(context):
    db = context.db
    newest = _paper(db, "Newest", day=DAY)
    older = _paper(db, "Older", day=DAY - timedelta(days=2))
    journal = _paper(db, "Journal", bucket=Bucket.JOURNAL, venue="JMLR", day=DAY - timedelta(days=30))
    no_slot = _paper(db, "No slot", bucket=Bucket.CONFERENCE, venue="ICLR")
    future = _paper(db, "Tomorrow", day=DAY + timedelta(days=1))
    read = _reserve(db, "Already read")
    failed = _paper(db, "Failed")
    db.set_status(failed, Status.SCREEN_FAILED, "Invalid JSON")
    members = {TOPIC: dict.fromkeys([newest, older, journal, no_slot, future, read, failed], 0.9)}
    unread = unread_members(db, context.profile, members, DAY)
    assert sorted(paper.id for paper, _ in unread[TOPIC]) == sorted([newest, older, journal])
    slots = read_slots(db, context.profile)
    # The profile's order, each slot's quota, and the unshown papers already in its Reserve.
    assert [(slot.venue, slot.quota, slot.reserve) for slot in slots] == [("arxiv", 2, 1), ("jmlr", 1, 0)]
    chosen = reading_list(context, Attributes(NoLabels(), ScreeningScore(), ConstantInterest()), unread, 2, slots)
    # Slot by slot: the journal slot, whose Reserve is emptier, reads first; the arXiv slot then reads its newest.
    assert [item.paper_id for item in chosen] == [journal, newest]
    assert chosen[1].estimates == {"interest": 0.5} and chosen[1].venue == "arxiv"
    # An extra round's one queue reads only its venue and topic, even one the profile's quotas leave out.
    only = unread_members(db, context.profile, members, DAY, only=RoundQuota(QueuePath.INTEREST, "iclr", 1, TOPIC))
    assert [paper.id for paper, _ in only[TOPIC]] == [no_slot]
    assert unread_members(db, context.profile, members, DAY,
                          only=RoundQuota(QueuePath.EXPLORE, "jmlr", 1)) == {TOPIC: []}


def test_a_read_paper_belongs_to_the_topic_its_screening_placed_it_in():
    from paperglean.membership import choose_topic, group_members

    accepted = {1: {"t_a": 0.9, "t_b": 0.6}, 2: {"t_a": 0.9, "t_b": 0.6}, 3: {"t_a": 0.7}, 4: {"t_b": 0.55, "t_a": 0.55}}
    # Unread papers: the highest probability (ties to the topic id that sorts first).
    assert group_members(accepted, ["t_a", "t_b"]) == {"t_a": {1: 0.9, 2: 0.9, 3: 0.7, 4: 0.55}, "t_b": {}}
    # Read papers: the Screening's topic when it accepts the paper, else as before.
    grouped = group_members(accepted, ["t_a", "t_b"], {1: "t_b", 3: "t_b", 4: None})
    assert grouped == {"t_a": {2: 0.9, 3: 0.7, 4: 0.55}, "t_b": {1: 0.6}}
    assert choose_topic({"t_a": 0.9}, "t_none") == "t_a"


def test_the_read_stage_and_rehoming_follow_the_screenings_topic(monkeypatch):
    import numpy as np

    from paperglean import daily
    from paperglean.attributes import load_attributes
    from paperglean.membership import MembershipModels, _TopicModel
    from paperglean.models import Extraction, ExtractionMethod, Screening

    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    loaded = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", settings.gate)
    topic = loaded.active_topics[0]
    second = replace(topic, id="t_second", quota={"arxiv": 1})
    no_slot = replace(topic, id="t_no_slot", quota={"jmlr": 1})
    profile = replace(loaded, topics=(topic, second, no_slot), paths={"interest": True, "explore": False},
                      quotas={"interest": {"arxiv": 1}, "explore": {}})
    space = settings.embedding.space
    # Every paper sits where t_icl scores 0.88, t_second 0.62 and t_no_slot 0.73.
    models = MembershipModels(model_version="v", embedding_model=space, topics={
        TOPIC: _TopicModel(np.array([2.0, 0.0]), 0.0), "t_second": _TopicModel(np.array([0.5, 0.0]), 0.0),
        "t_no_slot": _TopicModel(np.array([1.0, 0.0]), 0.0),
    })
    placed = {"To second": "t_second", "To no slot": "t_no_slot", "Unplaced": None}
    monkeypatch.setattr("paperglean.daily.extract_paper",
                        lambda _db, _http, _settings, paper_id: Extraction(paper_id=paper_id, method=ExtractionMethod.HTML))
    monkeypatch.setattr("paperglean.daily.screen_paper", lambda paper, _e, active, _s: Screening(
        paper_id=paper.id, llm_model="m", profile_hash=active.hash,
        output={**OUTPUT, "topic": {**OUTPUT["topic"], "topic_id": placed[paper.title]}}))
    with Database(":memory:") as db:
        ids = {}
        for title in placed:
            ids[title] = _paper(db, title)
            db.save_embedding(ids[title], space, np.array([1.0, 0.0], dtype=np.float32))
        # A background paper, so that no model is constant.
        db.save_embedding(_paper(db, "Background", bucket=Bucket.CONFERENCE, venue="Unlisted"), space,
                          np.array([-1.0, 0.0], dtype=np.float32))
        run = daily.open_run(db, settings, profile, DAY, force=False, extra=False)
        found = daily.find_members(run, models)
        # Unread: the highest probability.
        assert set(found[TOPIC]) == set(ids.values()) and not found["t_second"]
        daily.read_members(run, found, load_attributes(settings))
        homes = {row["paper_id"]: (row["topic_id"], round(row["membership"], 2)) for row in db.reserve_rows()}
        # Read: the Screening's topic when it accepts the paper and has a quota at its venue; otherwise as before.
        assert homes == {ids["To second"]: ("t_second", 0.62), ids["To no slot"]: (TOPIC, 0.88),
                         ids["Unplaced"]: (TOPIC, 0.88)}
        assert ids["To second"] in found["t_second"] and ids["To second"] not in found[TOPIC]
        queue_topic = db.conn.execute("SELECT queue_topic FROM screenings WHERE paper_id = ?",
                                      (ids["To second"],)).fetchone()[0]
        assert queue_topic == "t_second"
        # The next run's Members (and re-homing) keep each read paper where its Screening put it.
        again = daily.find_members(run, models)
        assert set(again["t_second"]) == {ids["To second"]}
        assert {row["paper_id"]: row["topic_id"] for row in db.reserve_rows()} == {
            paper_id: topic_id for paper_id, (topic_id, _) in homes.items()
        }
