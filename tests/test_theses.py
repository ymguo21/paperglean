"""What the reader already knows per topic, as theses: the screening label, what it withholds, filing published
cards, the upkeep call, facet saturation and rest, "seen enough", and the audit views."""

import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from paperglean.cards import read_cards
from paperglean.config import ConfigError, load_settings
from paperglean.decide import ThesisRule, decide
from paperglean.feedback import write_feedback
from paperglean.llm import LLMResult, Usage
from paperglean.llm import registry as backends
from paperglean.models import Bucket, Candidate, Extraction, ExtractionMethod, Paper, Screening, SourceRecord, Status
from paperglean.models import Path as QueuePath
from paperglean.pipeline import theses as pure
from paperglean.profile import load_profile
from paperglean.screen.llm import screen_paper
from paperglean.screen.settings import ScreeningSettings
from paperglean.screen.theses import check_thesis, thesis_block, with_thesis
from paperglean.store.db import Database
from paperglean.store.records import Thesis
from paperglean.theses import (
    check_upkeep, file_labelled, thesis_report, update_theses, upkeep, upkeep_input, withheld_report,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"
OUTPUT = json.loads((FIXTURES / "screen/matched.json").read_text())
TODAY = date(2026, 11, 21)
TOPIC = OUTPUT["topic"]["topic_id"]


def _thesis(thesis_id, *, facet=None, cards=1, last_seen="2026-11-01", seen_enough=False, recent=()):
    return Thesis(id=thesis_id, topic_id=TOPIC, statement=f"Thesis {thesis_id}.", source="screening",
                  facet_id=facet, created_on="2026-10-01", last_seen=last_seen, cards=cards,
                  seen_enough=seen_enough, recent=tuple(recent))


# Pure rules.

def test_all_theses_are_sent_unless_there_are_too_many():
    known = [_thesis(1, facet=2, cards=5), _thesis(2, facet=1), _thesis(3, facet=2, cards=9),
             _thesis(4, facet=1, last_seen="2026-11-10"), _thesis(5, cards=3)]
    assert [item.id for item in pure.theses_to_send(known, 1, 10)] == [1, 2, 3, 4, 5]
    # Too many: the candidate's facet first, then by cards and recency; sent in id order.
    assert [item.id for item in pure.theses_to_send(known, 1, 3)] == [2, 3, 4]
    assert [item.id for item in pure.theses_to_send(known, None, 2)] == [1, 3]


def test_what_a_label_withholds():
    known = _thesis(1)
    assert pure.withhold("new", None, 0, 2) is None
    assert pure.withhold(None, known, 9, 2) is None
    assert pure.withhold("repeat", known, 0, 2) == "repeat"
    assert pure.withhold("advance", known, 9, 2) is None
    assert pure.withhold("variant", known, 1, 2) is None
    assert pure.withhold("variant", known, 2, 2) == "limit"
    tired = _thesis(1, seen_enough=True)
    assert [pure.withhold(relation, tired, 0, 2) for relation in ("advance", "variant", "repeat")] == [
        "seen_enough", "seen_enough", "seen_enough",
    ]
    assert pure.withhold("repeat", None, 0, 2) is None


def test_saturation_and_rest():
    assert pure.saturation([], 0.25) == 1
    assert pure.saturation(["variant"], 0.25) == pytest.approx(2 / 3)
    assert pure.saturation(["variant", "repeat", "new", "advance"], 0.25) == pytest.approx(1 - 2 / 6)
    assert pure.saturation(["repeat"] * 10, 0.25) == 0.25
    rested = date(2026, 11, 10)
    assert pure.rest_factor(None, TODAY, 14, False) == 1
    assert pure.rest_factor(rested, TODAY, 14, False) == 0
    assert pure.rest_factor(rested, rested + timedelta(days=14), 14, False) == pure.RETURN_WEIGHT
    states = pure.facet_states(
        [1, 2, 3], {1: [("variant", "2026-11-20"), ("repeat", "2026-11-20")], 3: [("advance", "2026-11-15")]},
        {3: rested, 2: rested}, TODAY, floor=0.25, rest_days=14,
    )
    # Facet 3 rested, but an advance appeared in it since: it is back at full weight.
    assert (states[1].factor, states[2].factor, states[3].factor) == (0.5, 0, 1)


# The screening request.

def test_the_thesis_block_and_schema():
    block = thesis_block("In-Context  Learning", [_thesis(4, recent=("Shows it for RL.",)), _thesis(9)],
                         "Simplified Chinese")
    assert '"In-Context Learning"' in block
    assert "[4] Thesis 4.\n  - added: Shows it for RL.\n[9] Thesis 9." in block
    assert "in one sentence in Simplified Chinese" in block and "in English, at the same grain" in block
    schema = with_thesis({"type": "object", "properties": {"a": {}}, "required": ["a"]})
    assert schema["required"] == ["a", "thesis"] and set(schema["properties"]) == {"a", "thesis"}
    with pytest.raises(ValueError, match="must have properties"):
        with_thesis({"type": "object"})


def test_check_thesis():
    sent = [_thesis(4)]
    output = {"thesis": {"thesis_id": 4, "new_thesis": " A  thesis. ", "relation": "new", "adds": "x"}}
    check_thesis(output, sent)
    assert output["thesis"] == {"thesis_id": None, "new_thesis": "A thesis.", "relation": "new", "adds": "x"}
    with pytest.raises(ValueError, match="must be stated"):
        check_thesis({"thesis": {"thesis_id": None, "new_thesis": "", "relation": "new", "adds": ""}}, sent)
    with pytest.raises(ValueError, match="not sent"):
        check_thesis({"thesis": {"thesis_id": 5, "new_thesis": "", "relation": "variant", "adds": ""}}, sent)
    variant = {"thesis": {"thesis_id": 4, "new_thesis": "stray", "relation": "variant", "adds": "y"}}
    check_thesis(variant, sent)
    assert variant["thesis"]["new_thesis"] == ""


class FakeBackend:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        return LLMResult(next(self.answers), Usage(10, 4, 3))

    def close(self):
        pass


@pytest.fixture
def fake_llm(monkeypatch):
    holder = {}

    def use(answers):
        holder["client"] = FakeBackend(answers)
        if backends.get("fake_thesis_llm") is None:
            backends.register(backends.LLMBackend(
                name="fake_thesis_llm", factory=lambda ctx: holder["client"], needs_api_key=False,
            ))
        return holder["client"]

    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = load_settings()
    settings = replace(settings, llm=replace(settings.llm, backend="fake_thesis_llm"),
                       screening=ScreeningSettings(rubric="ml", profiles=()))
    return use, settings


def _paper_inputs(settings):
    profile = load_profile(FIXTURES / "profile_with_seeds.yaml", settings.gate)
    paper = Paper(
        id=1, norm_title="x", first_seen_at="", updated_at="", status=Status.EMBEDDED, title="Paired prompts",
        abstract="The abstract.", authors=(), bucket=Bucket.ARXIV, paper_date=TODAY, url="https://example.test/p",
    )
    extraction = Extraction(paper_id=1, method=ExtractionMethod.HTML, outline=("Introduction",), intro="Intro.")
    return paper, extraction, profile


def test_screening_with_theses_asks_for_the_label_and_without_them_is_unchanged(fake_llm):
    use, settings = fake_llm
    paper, extraction, profile = _paper_inputs(settings)
    labelled = {**OUTPUT, "thesis": {"thesis_id": 4, "new_thesis": "", "relation": "variant", "adds": "For RL."}}
    client = use([OUTPUT, labelled])
    plain = screen_paper(paper, extraction, profile, settings)
    with_known = screen_paper(paper, extraction, profile, settings, theses=[_thesis(4)], thesis_topic="Topic")
    before, after = client.requests
    # The instructions, the cached prefix, are the same; the theses follow the paper in the input.
    assert after.instructions == before.instructions
    assert after.input.startswith(before.input) and "[4] Thesis 4." in after.input
    assert "thesis" not in before.schema["properties"] and "thesis" in after.schema["required"]
    assert "thesis" not in plain.output and with_known.output["thesis"]["relation"] == "variant"


def test_a_label_naming_a_thesis_not_sent_is_retried(fake_llm):
    use, settings = fake_llm
    paper, extraction, profile = _paper_inputs(settings)
    wrong = {**OUTPUT, "thesis": {"thesis_id": 99, "new_thesis": "", "relation": "repeat", "adds": ""}}
    right = {**OUTPUT, "thesis": {"thesis_id": None, "new_thesis": "A new thesis.", "relation": "new", "adds": "x"}}
    client = use([wrong, right])
    screening = screen_paper(paper, extraction, profile, settings, theses=[_thesis(4)], thesis_topic="Topic")
    assert len(client.requests) == 2 and screening.output["thesis"]["relation"] == "new"


# The decision.

def _candidate(path=QueuePath.INTEREST):
    return Candidate(
        paper_id=1, run_date=TODAY, path=path, queue=f"{path.value}.arxiv",
        queue_topic=TOPIC if path == QueuePath.INTEREST else None, queue_pos=1, gate_score=0.5,
        topic_scores={}, gate_model_version=None,
    )


def _screening(relation, thesis_id, *, topic=TOPIC):
    output = {**OUTPUT, "topic": {**OUTPUT["topic"], "topic_id": topic},
              "thesis": {"thesis_id": thesis_id, "new_thesis": "" if thesis_id else "New.", "relation": relation,
                         "adds": "Adds."}}
    return Screening(paper_id=1, llm_model="m", profile_hash="h", output=output)


def test_decide_withholds_repeats_and_variants_over_the_limit():
    rule = ThesisRule(sent=[_thesis(4)], variants=lambda thesis_id: 2, limit=2)
    repeat = decide(_candidate(), _screening("repeat", 4), 1, rule)
    assert (repeat.passed, repeat.reject_reason, repeat.thesis_withheld, repeat.thesis_id) == (
        False, "repeat", "repeat", 4,
    )
    over = decide(_candidate(), _screening("variant", 4), 1, rule)
    assert (over.passed, over.thesis_withheld) == (False, "limit")
    room = decide(_candidate(), _screening("variant", 4), 1, replace(rule, variants=lambda _: 1))
    assert (room.passed, room.thesis_relation) == (True, "variant")
    advance = decide(_candidate(), _screening("advance", 4), 1, rule)
    assert advance.passed and advance.thesis_relation == "advance"
    assert decide(_candidate(), _screening("new", None), 1, rule).passed
    adjacent = decide(_candidate(), _screening("repeat", 4, topic=None), 1, rule)
    assert adjacent.passed and adjacent.thesis_withheld is None
    plain = decide(_candidate(), _screening("repeat", 4), 1)
    assert plain.passed and plain.thesis_relation is None
    low = decide(_candidate(), _screening("repeat", 4), 5, rule)
    assert low.reject_reason == "low_quality" and low.thesis_withheld is None


# Filing published cards.

def _card(db, title, *, day=TODAY, relation=None, thesis_id=None, card_no=1, topic=TOPIC, gist="Gist."):
    paper_id = db.upsert_paper(SourceRecord(
        title=title, abstract="Abstract", authors=(), paper_date=day, url=f"https://example.test/{title}",
        bucket=Bucket.ARXIV, source="fixture", source_id=title,
    ))
    output = json.loads(json.dumps(OUTPUT))
    output["summary"]["gist"] = gist
    output["topic"]["topic_id"] = topic
    if relation is not None:
        output["thesis"] = {"thesis_id": thesis_id, "new_thesis": f"{title} thesis." if relation == "new" else "",
                            "relation": relation, "adds": f"{title} adds."}
    db.insert_screening(
        paper_id=paper_id, run_date=day, path="interest", queue="interest.arxiv", queue_topic=TOPIC, queue_pos=1,
        gate_score=0.5, gate_topic_id=TOPIC, llm_model="m", profile_hash="h", output=output, quality=4,
        score_capped=False, topic_id=topic, suggested_topic=None, passed=True, reject_reason=None, tokens_in=0,
        tokens_cached=0, tokens_out=0, selection=None, thesis_id=thesis_id, thesis_relation=relation,
    )
    db.set_card_number(paper_id, card_no)
    return paper_id


def test_labelled_cards_are_filed_whether_read_or_not():
    with Database(":memory:") as db:
        _card(db, "Starts", relation="new", card_no=1)
        assert file_labelled(db, TOPIC, TODAY) == 1
        [thesis] = db.theses(TOPIC, recent=3)
        assert (thesis.statement, thesis.source, thesis.cards, thesis.recent) == (
            "Starts thesis.", "screening", 1, ("Starts adds.",),
        )
        _card(db, "Variant", relation="variant", thesis_id=thesis.id, card_no=2)
        _card(db, "Unlabelled", card_no=3)
        _card(db, "Elsewhere", relation="new", card_no=4, topic=None)
        assert file_labelled(db, TOPIC, TODAY) == 1
        assert [card["title"] for card in db.unfiled_cards(TOPIC)] == ["Unlabelled"]
        assert db.theses(TOPIC, recent=1)[0].recent == ("Variant adds.",)
        assert db.count_thesis_variants(thesis.id, since=TODAY) == 1


def test_seen_enough_is_a_mark_not_a_rating_and_is_reversible():
    with Database(":memory:") as db:
        paper_id = _card(db, "Card", relation="new")
        file_labelled(db, TOPIC, TODAY)
        feedback = write_feedback(db, f"{TODAY.isoformat()}/1", seen_enough="thesis")
        assert feedback["seen_enough"] == "thesis" and feedback["interest"] is None and not feedback["read"]
        assert db.theses(TOPIC)[0].seen_enough
        assert write_feedback(db, f"{TODAY.isoformat()}/1", seen_enough="")["seen_enough"] is None
        assert not db.theses(TOPIC)[0].seen_enough
        with pytest.raises(ValueError, match="seen_enough must be"):
            write_feedback(db, f"{TODAY.isoformat()}/1", seen_enough="insight")
        assert all(row["paper_id"] != paper_id or row["interest"] is None for row in db.gate_feedback())


# The upkeep call.

def test_upkeep_groups_cards_into_theses_when_a_topic_has_none(fake_llm):
    use, settings = fake_llm
    profile = load_profile(FIXTURES / "profile_with_seeds.yaml", settings.gate)
    profile = replace(profile, topics=(profile.active_topics[0],))
    with Database(":memory:") as db:
        ids = [_card(db, f"Card {index}", card_no=index + 1, gist=f"Gist {index}.") for index in range(3)]
        client = use([{
            "new_theses": [{"key": "N1", "statement": "Models run algorithms in context."},
                           {"key": "N2", "statement": "Demonstrations matter."}],
            "file": [{"card": ids[0], "thesis": "N1", "relation": "new", "adds": "First."},
                     {"card": ids[1], "thesis": "N1", "relation": "variant", "adds": "Second."},
                     {"card": ids[2], "thesis": "N2", "relation": "new", "adds": "Third."}],
            "merge": [], "split": [], "move": [], "rewrite": [],
        }])
        theses, stats, usage = update_theses(db, settings, profile, {}, TODAY)
        entry = stats[TOPIC]
        assert entry["upkeep"] == {"filed": 3, "created": 2, "merged": 0, "moved": 0, "rewritten": 0}
        assert (entry["theses"], entry["unfiled"], usage["calls"]) == (2, 0, 1)
        assert [(item.statement, item.cards, item.source) for item in theses[TOPIC].known] == [
            ("Models run algorithms in context.", 2, "grouping"), ("Demonstrations matter.", 1, "grouping"),
        ]
        request = client.requests[0]
        assert request.name == "thesis_upkeep" and "Current theses:\n(none)" in request.input
        assert f"[card {ids[0]}] Card 0. Gist: Gist 0." in request.input
        assert "in one sentence in\n  English." in request.instructions
        # Nothing waits and the list did not change: no further call.
        _, stats, usage = update_theses(db, settings, profile, {}, TODAY + timedelta(days=30))
        assert "upkeep" not in stats[TOPIC] and usage["calls"] == 0
        report = thesis_report(db, profile)
        assert [card["relation"] for card in report[0]["theses"][0]["cards"]] == ["new", "variant"]
        assert report[0]["theses"][0]["cards"][0]["read"] is False


def test_upkeep_merges_splits_moves_and_rewrites(fake_llm):
    use, settings = fake_llm
    with Database(":memory:") as db:
        cards = [_card(db, f"Card {index}", card_no=index + 1, relation="new") for index in range(4)]
        file_labelled(db, TOPIC, TODAY)
        ids = [item.id for item in db.theses(TOPIC)]
        waiting = _card(db, "Waiting", card_no=5)
        use([{
            "new_theses": [{"key": "N1", "statement": "A fresh thesis."}],
            "file": [{"card": waiting, "thesis": f"T{ids[3]}", "relation": "variant", "adds": "Waits."}],
            "merge": [{"ids": ids[:2], "statement": "Merged."}],
            "split": [{"id": ids[2], "statement": "Split off.", "cards": [cards[2]]}],
            "move": [{"card": cards[3], "thesis": "N1"}],
            "rewrite": [{"id": ids[3], "statement": "Rewritten."}],
        }])
        usage = {"calls": 0, "tokens_in": 0, "tokens_cached": 0, "tokens_out": 0}
        changed = upkeep(db, settings, TOPIC, "Topic", "English", TODAY, usage)
        assert changed == {"filed": 1, "created": 2, "merged": 1, "moved": 1, "rewritten": 1}
        known = {item.statement: item.cards for item in db.theses(TOPIC)}
        assert known == {"Merged.": 2, "Rewritten.": 1, "Split off.": 1, "A fresh thesis.": 1}
        assert db.active_thesis_id(ids[1]) == ids[0]


@pytest.mark.parametrize("change", [
    {"file": []},
    {"file": [{"card": 2, "thesis": "T9", "relation": "new", "adds": ""}]},
    {"merge": [{"ids": [1], "statement": "x"}]},
    {"split": [{"id": 1, "statement": "x", "cards": [3]}]},
    {"move": [{"card": 99, "thesis": "T1"}]},
    {"rewrite": [{"id": 1, "statement": " "}]},
    {"new_theses": [{"key": "X", "statement": "x"}]},
])
def test_an_invalid_upkeep_reply_is_rejected(change):
    output = {"new_theses": [], "file": [{"card": 2, "thesis": "T1", "relation": "variant", "adds": "a"}],
              "merge": [], "split": [], "move": [], "rewrite": [], **change}
    with pytest.raises(ValueError):
        check_upkeep(output, {1}, {2}, {1: 1})


def test_upkeep_input_lists_theses_with_their_cards_and_the_waiting_ones():
    text = upkeep_input("Topic", [_thesis(3)],
                        [{"thesis_id": 3, "paper_id": 7, "title": "Filed", "adds": "Added."}],
                        [{"paper_id": 8, "title": "Waiting", "output": OUTPUT}])
    assert "[T3] Thesis 3.\n  [card 7] Filed: Added." in text and "[card 8] Waiting. Gist:" in text


def test_thesis_settings_are_validated(isolated_home):
    (isolated_home / "alice" / "settings.yaml").write_text("theses: {saturation_floor: 2}\n")
    with pytest.raises(ConfigError, match=r"theses\.saturation_floor must be between 0 and 1"):
        load_settings(credentials=False)
    (isolated_home / "alice" / "settings.yaml").write_text("theses: {max_sent: 0}\n")
    with pytest.raises(ConfigError, match=r"theses\.max_sent"):
        load_settings(credentials=False)


# The daily run: a repeat is withheld, does not fill its slot, and is listed.

def test_a_repeat_is_withheld_and_its_slot_tries_the_next_spare(monkeypatch):
    from paperglean.daily import open_run, plan_round, screen_candidates
    from paperglean.theses import TopicTheses

    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = load_settings()
    loaded = load_profile(FIXTURES / "profile_with_seeds.yaml", settings.gate)
    profile = replace(loaded, topics=(loaded.active_topics[0],), paths={"interest": True, "explore": False},
                      quotas={"interest": {"arxiv": 1}, "explore": {}})
    monkeypatch.setattr("paperglean.daily.extract_paper",
                        lambda _db, _http, _settings, paper_id: Extraction(paper_id=paper_id,
                                                                            method=ExtractionMethod.HTML))
    sent = []

    def screen(paper, _extraction, _profile, _settings, *, theses=(), thesis_topic=None):
        sent.append([item.id for item in theses])
        repeat = paper.title == "First"
        output = {**OUTPUT, "thesis": {"thesis_id": 7 if repeat else None, "new_thesis": "" if repeat else "New.",
                                       "relation": "repeat" if repeat else "new", "adds": f"{paper.title}."}}
        return Screening(paper_id=paper.id, llm_model="m", profile_hash="h", output=output)

    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    with Database(":memory:") as db:
        candidates = []
        for position, title in enumerate(("First", "Second"), 1):
            paper_id = db.upsert_paper(SourceRecord(
                title=title, abstract="A", authors=(), paper_date=TODAY, url=f"https://example.test/{title}",
                bucket=Bucket.ARXIV, source="fixture", source_id=title,
            ))
            db.set_status(paper_id, Status.EMBEDDED)
            candidates.append(Candidate(
                paper_id=paper_id, run_date=TODAY, path=QueuePath.INTEREST, queue="interest.arxiv",
                queue_topic=TOPIC, queue_pos=position, gate_score=0.5, topic_scores={TOPIC: 0.5},
                gate_model_version=None, selection={"facet": {"id": 3, "member": True}},
            ))
        run = open_run(db, settings, profile, TODAY, force=False, extra=False)
        plan = plan_round(run)
        screen_candidates(run, candidates, plan, {TOPIC: TopicTheses(TOPIC, "Topic", [_thesis(7, facet=3)])})
        entry = run.stats.queues[f"interest.arxiv/{TOPIC}"]
        assert (entry.screened, entry.cards, entry.rejected_repeat) == (2, 1, 1)
        assert sent == [[7], [7]]
        [withheld] = withheld_report(db)
        assert (withheld["title"], withheld["withheld"], withheld["thesis"]["id"], withheld["adds"]) == (
            "First", "repeat", 7, "First.",
        )


def test_cards_say_which_thesis_an_advance_advances():
    settings = load_settings()
    profile = load_profile(FIXTURES / "profile_with_seeds.yaml", settings.gate)
    with Database(":memory:") as db:
        _card(db, "Base", card_no=1, relation="new")
        file_labelled(db, TOPIC, TODAY)
        [base] = db.theses(TOPIC)
        _card(db, "Advance", card_no=2, relation="advance", thesis_id=base.id)
        db.finish_run(db.start_run("daily"), stats={"run_date": TODAY.isoformat(), "queues": {}})
        cards = {card["title"]: card for card in read_cards(db, profile, TODAY)["cards"]}
        assert cards["Base"]["thesis"] == {"relation": "new", "thesis": "Base thesis.", "adds": "Base adds."}
        assert cards["Advance"]["thesis"] == {"relation": "advance", "thesis": "Base thesis.",
                                              "adds": "Advance adds."}


def test_a_resting_facet_takes_no_picks():
    from paperglean.facets import update_facets
    from paperglean.gate import GateModels, _TopicModel
    from paperglean.models import PoolScore
    from paperglean.select import select_candidates

    settings = load_settings(credentials=False)
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=3))
    settings = replace(settings, facets=replace(settings.facets, max_facets=2, explore_share=0.0))
    loaded = load_profile(FIXTURES / "profile_with_seeds.yaml", settings.gate)
    profile = replace(loaded, topics=(loaded.active_topics[0],), paths={"interest": True, "explore": False},
                      quotas={"interest": {"iclr": 1}, "explore": {}})
    topic_id = profile.active_topics[0].id
    model = _TopicModel(np.array([1.0, 1.0, 1.0]), -0.5)
    models = GateModels(model_version="v", embedding_model=settings.embedding.space, topics={topic_id: model},
                        membership={topic_id: model})
    rng = np.random.default_rng(0)
    with Database(":memory:") as db:
        ids = []
        for axis in (0, 1):
            for index in range(20):
                paper_id = db.upsert_paper(SourceRecord(
                    title=f"P{axis}-{index}", abstract="A", authors=(), paper_date=TODAY - timedelta(days=30),
                    bucket=Bucket.CONFERENCE, source="f", source_id=f"P{axis}-{index}", url="https://e.test/p",
                    venue="ICLR", venue_year=2026,
                ))
                db.save_embedding(paper_id, settings.embedding.space,
                                  (np.eye(3)[axis] + rng.normal(0, 0.05, 3)).astype(np.float32))
                db.set_status(paper_id, Status.EMBEDDED)
                ids.append(paper_id)
        facets, _ = update_facets(db, settings, profile, models, TODAY)
        topic_facets = facets[topic_id]
        first, second = topic_facets.facet_of[ids[0]], topic_facets.facet_of[ids[20]]
        scores = [PoolScore(paper_id=paper_id, gate_score=0.9 if paper_id in ids[:20] else 0.5,
                            topic_scores={topic_id: 0.9 if paper_id in ids[:20] else 0.5}, gate_model_version="v")
                  for paper_id in ids]
        picks = select_candidates(db, settings, profile, scores, TODAY, facets=facets,
                                  facet_factors={topic_id: {first: 0.0, second: 1.0}})
        assert picks and all(topic_facets.facet_of[candidate.paper_id] == second for candidate in picks)
        assert picks[0].selection["facet"]["weight_factor"] == 1.0
