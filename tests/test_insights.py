"""What the reader knows per topic: the insight list, the screening label, what it withholds, facet saturation and
rest, "seen enough", consolidation, and the audit views."""

import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from paperglean.cards import read_cards
from paperglean.config import ConfigError, load_settings
from paperglean.decide import InsightRule, decide
from paperglean.feedback import write_feedback
from paperglean.insights import check_consolidation, consolidate, grow, insight_report, update_insights, withheld_report
from paperglean.llm import LLMResult, Usage
from paperglean.llm import registry as backends
from paperglean.models import Bucket, Candidate, Extraction, ExtractionMethod, Paper, Screening, SourceRecord, Status
from paperglean.models import Path as QueuePath
from paperglean.pipeline import insights as pure
from paperglean.profile import load_profile
from paperglean.screen.insights import check_insight, insight_block, with_insight
from paperglean.screen.llm import screen_paper
from paperglean.screen.settings import ScreeningSettings
from paperglean.store.db import Database
from paperglean.store.records import Insight

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"
OUTPUT = json.loads((FIXTURES / "screen/matched.json").read_text())
TODAY = date(2026, 11, 21)
TOPIC = OUTPUT["topic"]["topic_id"]


def _insight(insight_id, *, facet=None, support=1, last_seen="2026-11-01", seen_enough=False):
    return Insight(id=insight_id, topic_id=TOPIC, statement=f"Insight {insight_id}.", source="screening",
                   facet_id=facet, created_on="2026-10-01", last_seen=last_seen, support=support,
                   seen_enough=seen_enough)


# Pure rules.

def test_the_candidates_facet_comes_first_then_support_and_recency():
    known = [_insight(1, facet=2, support=5), _insight(2, facet=1, support=1), _insight(3, facet=2, support=9),
             _insight(4, facet=1, support=1, last_seen="2026-11-10"), _insight(5, facet=None, support=3)]
    assert [item.id for item in pure.insights_to_send(known, 1, 10)] == [4, 2, 3, 1, 5]
    assert [item.id for item in pure.insights_to_send(known, 1, 3)] == [4, 2, 3]
    assert [item.id for item in pure.insights_to_send(known, None, 2)] == [3, 1]


def test_what_a_label_withholds():
    known = _insight(1)
    assert pure.withhold("new", None, 0, 2) is None
    assert pure.withhold(None, known, 9, 2) is None
    assert pure.withhold("repeat", known, 0, 2) == "repeat"
    assert pure.withhold("new_setting", known, 1, 2) is None
    assert pure.withhold("new_setting", known, 2, 2) == "limit"
    tired = _insight(1, seen_enough=True)
    assert pure.withhold("new_setting", tired, 0, 2) == "seen_enough"
    assert pure.withhold("repeat", tired, 0, 2) == "seen_enough"
    # A label naming nothing sent publishes the paper.
    assert pure.withhold("repeat", None, 0, 2) is None


def test_saturation_and_rest():
    assert pure.saturation([], 0.25) == 1
    assert pure.saturation(["repeat"], 0.25) == pytest.approx(2 / 3)
    assert pure.saturation(["repeat", "new_setting", "new", "new"], 0.25) == pytest.approx(1 - 2 / 6)
    assert pure.saturation(["repeat"] * 10, 0.25) == 0.25
    rested = date(2026, 11, 10)
    assert pure.rest_factor(None, TODAY, 14, False) == 1
    assert pure.rest_factor(rested, TODAY, 14, False) == 0
    assert pure.rest_factor(rested, rested + timedelta(days=14), 14, False) == pure.RETURN_WEIGHT
    assert pure.rest_factor(rested, TODAY, 14, True) == 1
    states = pure.facet_states(
        [1, 2, 3], {1: [("repeat", "2026-11-20"), ("repeat", "2026-11-20")], 3: [("new", "2026-11-15")]},
        {3: rested, 2: rested}, TODAY, floor=0.25, rest_days=14,
    )
    # Facet 3 rested, but a new insight appeared in it since: it is back at full weight.
    assert (states[1].factor, states[2].factor, states[3].factor) == (0.5, 0, 1)


# The screening request.

def test_the_insight_block_and_schema():
    block = insight_block("In-Context  Learning", [_insight(4), _insight(9)], "Simplified Chinese")
    assert '"In-Context Learning"' in block and "[4] Insight 4.\n[9] Insight 9." in block
    assert "one sentence in Simplified Chinese" in block
    schema = with_insight({"type": "object", "properties": {"a": {}}, "required": ["a"]})
    assert schema["required"] == ["a", "insight"] and set(schema["properties"]) == {"a", "insight"}
    with pytest.raises(ValueError, match="must have properties"):
        with_insight({"type": "object"})


def test_check_insight():
    sent = [_insight(4)]
    output = {"insight": {"statement": " A  claim. ", "relation": "new", "known_id": 4, "difference": "x"}}
    check_insight(output, sent)
    assert output["insight"] == {"statement": "A claim.", "relation": "new", "known_id": None, "difference": ""}
    with pytest.raises(ValueError, match="not sent"):
        check_insight({"insight": {"statement": "A.", "relation": "repeat", "known_id": 5, "difference": ""}}, sent)
    with pytest.raises(ValueError, match="empty"):
        check_insight({"insight": {"statement": " ", "relation": "new", "known_id": None, "difference": ""}}, sent)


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
        if backends.get("fake_insight_llm") is None:
            backends.register(backends.LLMBackend(
                name="fake_insight_llm", factory=lambda ctx: holder["client"], needs_api_key=False,
            ))
        return holder["client"]

    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = load_settings()
    settings = replace(settings, llm=replace(settings.llm, backend="fake_insight_llm"),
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


def test_screening_with_known_insights_asks_for_the_label_and_without_them_is_unchanged(fake_llm):
    use, settings = fake_llm
    paper, extraction, profile = _paper_inputs(settings)
    labelled = {**OUTPUT, "insight": {"statement": "A claim.", "relation": "repeat", "known_id": 4, "difference": ""}}
    client = use([OUTPUT, labelled])
    plain = screen_paper(paper, extraction, profile, settings)
    with_known = screen_paper(paper, extraction, profile, settings, insights=[_insight(4)], insight_topic="Topic")
    before, after = client.requests
    # The instructions, the cached prefix, are the same; the list follows the paper in the input.
    assert after.instructions == before.instructions
    assert after.input.startswith(before.input) and "[4] Insight 4." in after.input
    assert "insight" not in before.schema["properties"] and "insight" in after.schema["required"]
    assert "insight" not in plain.output and with_known.output["insight"]["relation"] == "repeat"


def test_a_label_naming_an_insight_not_sent_is_retried(fake_llm):
    use, settings = fake_llm
    paper, extraction, profile = _paper_inputs(settings)
    wrong = {**OUTPUT, "insight": {"statement": "A claim.", "relation": "repeat", "known_id": 99, "difference": ""}}
    right = {**OUTPUT, "insight": {"statement": "A claim.", "relation": "new", "known_id": None, "difference": ""}}
    client = use([wrong, right])
    screening = screen_paper(paper, extraction, profile, settings, insights=[_insight(4)], insight_topic="Topic")
    assert len(client.requests) == 2 and screening.calls == 2 and screening.output["insight"]["relation"] == "new"


# The decision.

def _candidate(path=QueuePath.INTEREST, queue_topic=TOPIC):
    return Candidate(
        paper_id=1, run_date=TODAY, path=path, queue=f"{path.value}.arxiv",
        queue_topic=queue_topic if path == QueuePath.INTEREST else None, queue_pos=1, gate_score=0.5,
        topic_scores={}, gate_model_version=None,
    )


def _screening(relation, known_id, *, topic=TOPIC):
    output = {**OUTPUT, "topic": {**OUTPUT["topic"], "topic_id": topic},
              "insight": {"statement": "Claim.", "relation": relation, "known_id": known_id, "difference": ""}}
    return Screening(paper_id=1, llm_model="m", profile_hash="h", output=output)


def test_decide_withholds_repeats_and_variants_over_the_limit():
    rule = InsightRule(sent=[_insight(4)], variants=lambda insight_id: 2, limit=2)
    repeat = decide(_candidate(), _screening("repeat", 4), 1, rule)
    assert (repeat.passed, repeat.reject_reason, repeat.insight_withheld, repeat.insight_id) == (
        False, "repeat", "repeat", 4,
    )
    over = decide(_candidate(), _screening("new_setting", 4), 1, rule)
    assert (over.passed, over.insight_withheld) == (False, "limit")
    room = decide(_candidate(), _screening("new_setting", 4), 1, replace(rule, variants=lambda _: 1))
    assert (room.passed, room.insight_relation, room.insight_withheld) == (True, "new_setting", None)
    new = decide(_candidate(), _screening("new", None), 1, rule)
    assert new.passed and new.insight_relation == "new"
    # A paper screening placed under another topic is not judged against this topic's insights.
    adjacent = decide(_candidate(), _screening("repeat", 4, topic=None), 1, rule)
    assert adjacent.passed and adjacent.insight_withheld is None and adjacent.insight_relation == "repeat"
    # Without a rule (Explore, or a topic with no known insights) nothing changes.
    plain = decide(_candidate(), _screening("repeat", 4), 1)
    assert plain.passed and plain.insight_relation is None
    # A low-quality paper keeps its reason.
    low = decide(_candidate(), _screening("repeat", 4), 5, rule)
    assert low.reject_reason == "low_quality" and low.insight_withheld is None


# The list, from read cards.

def _settings():
    loaded = load_settings(credentials=False)
    return replace(loaded, embedding=replace(loaded.embedding, dimensions=3))


def _card(db, title, *, day=TODAY, label=None, insight_id=None, card_no=1, topic=TOPIC, read=True,
          central_claim="The central claim."):
    paper_id = db.upsert_paper(SourceRecord(
        title=title, abstract="Abstract", authors=(), paper_date=day, url=f"https://example.test/{title}",
        bucket=Bucket.ARXIV, source="fixture", source_id=title,
    ))
    output = json.loads(json.dumps(OUTPUT))
    output["quality"]["central_claim"] = central_claim
    output["topic"]["topic_id"] = topic
    if label is not None:
        output["insight"] = {"statement": f"{title} insight.", "relation": label, "known_id": insight_id,
                             "difference": "In a new setting." if label == "new_setting" else ""}
    db.insert_screening(
        paper_id=paper_id, run_date=day, path="interest", queue="interest.arxiv", queue_topic=TOPIC, queue_pos=1,
        gate_score=0.5, gate_topic_id=TOPIC, llm_model="m", profile_hash="h", output=output, quality=4,
        score_capped=False, topic_id=topic, suggested_topic=None, passed=True, reject_reason=None, tokens_in=0,
        tokens_cached=0, tokens_out=0, selection=None, insight_id=insight_id, insight_relation=label,
    )
    db.set_card_number(paper_id, card_no)
    if read:
        write_feedback(db, f"{day.isoformat()}/{card_no}", read=True)
    return paper_id


def test_the_list_grows_only_from_read_cards():
    with Database(":memory:") as db:
        _card(db, "Old card", card_no=1, central_claim="Transformers implement gradient descent in context.")
        _card(db, "Unread card", card_no=2, read=False)
        _card(db, "Elsewhere", card_no=3, topic=None)
        assert grow(db, TOPIC, TODAY) == (1, 0)
        [first] = db.insights(TOPIC)
        assert (first.statement, first.source, first.support) == (
            "Transformers implement gradient descent in context.", "card", 1,
        )
        _card(db, "Labelled new", card_no=4, label="new")
        _card(db, "Labelled variant", card_no=5, label="new_setting", insight_id=first.id)
        assert grow(db, TOPIC, TODAY) == (1, 1)
        known = {item.statement: item for item in db.insights(TOPIC)}
        assert known["Transformers implement gradient descent in context."].support == 2
        assert known["Labelled new insight."].source == "screening"
        # Reading the earlier unread card now adds it too, and nothing is added twice.
        write_feedback(db, f"{TODAY.isoformat()}/2", read=True)
        assert grow(db, TOPIC, TODAY) == (1, 0) and grow(db, TOPIC, TODAY) == (0, 0)


def test_seen_enough_is_a_mark_not_a_rating_and_is_reversible():
    with Database(":memory:") as db:
        paper_id = _card(db, "Card", read=False)
        feedback = write_feedback(db, f"{TODAY.isoformat()}/1", seen_enough="insight")
        assert feedback["seen_enough"] == "insight" and feedback["interest"] is None
        grow(db, TOPIC, TODAY)
        assert db.insights(TOPIC)[0].seen_enough
        assert write_feedback(db, f"{TODAY.isoformat()}/1", seen_enough="")["seen_enough"] is None
        assert not db.insights(TOPIC)[0].seen_enough
        with pytest.raises(ValueError, match="seen_enough must be"):
            write_feedback(db, f"{TODAY.isoformat()}/1", seen_enough="topic")
        # The gate never sees it.
        assert all(row["paper_id"] != paper_id or row["interest"] is None for row in db.gate_feedback())


# Consolidation.

def test_consolidation_merges_and_rewrites_with_one_call(fake_llm):
    use, settings = fake_llm
    with Database(":memory:") as db:
        for index in range(3):
            _card(db, f"Card {index}", card_no=index + 1, central_claim=f"Claim {index}.")
        grow(db, TOPIC, TODAY)
        ids = [item.id for item in db.insights(TOPIC)]
        client = use([{"merge": [{"ids": ids[:2], "statement": "One insight."}],
                       "rewrite": [{"id": ids[2], "statement": "A clearer insight."}]}])
        usage = {"calls": 0, "tokens_in": 0, "tokens_cached": 0, "tokens_out": 0}
        assert consolidate(db, settings, TOPIC, TODAY, usage) == {"merged": 2, "rewritten": 1}
        assert usage == {"calls": 1, "tokens_in": 10, "tokens_cached": 4, "tokens_out": 3}
        known = db.insights(TOPIC)
        assert [(item.id, item.statement, item.support) for item in known] == [
            (ids[0], "One insight.", 2), (ids[2], "A clearer insight.", 1),
        ]
        assert db.active_insight_id(ids[1]) == ids[0]
        assert "[" in client.requests[0].input and client.requests[0].name == "insight_consolidation"
        assert db.consolidation(TOPIC)[0] == TODAY.isoformat()


@pytest.mark.parametrize("output", [
    {"merge": [{"ids": [1], "statement": "x"}], "rewrite": []},
    {"merge": [{"ids": [1, 9], "statement": "x"}], "rewrite": []},
    {"merge": [{"ids": [1, 2], "statement": "x"}], "rewrite": [{"id": 2, "statement": "y"}]},
    {"merge": [], "rewrite": [{"id": 1, "statement": " "}]},
])
def test_an_invalid_consolidation_is_rejected(output):
    with pytest.raises(ValueError):
        check_consolidation(output, {1, 2, 3})


def test_update_insights_consolidates_once_and_reports(fake_llm):
    use, settings = fake_llm
    profile = load_profile(FIXTURES / "profile_with_seeds.yaml", settings.gate)
    profile = replace(profile, topics=(profile.active_topics[0],))
    with Database(":memory:") as db:
        for index in range(2):
            _card(db, f"Card {index}", card_no=index + 1, central_claim=f"Claim {index}.")
        use([{"merge": [], "rewrite": []}])
        insights, stats, usage = update_insights(db, settings, profile, {}, TODAY)
        assert stats[profile.active_topics[0].id] == {
            "added": 2, "linked": 0, "consolidated": {"merged": 0, "rewritten": 0}, "known": 2, "facets": {},
        }
        assert usage["calls"] == 1
        # Unchanged list: no second call.
        _, stats, usage = update_insights(db, settings, profile, {}, TODAY + timedelta(days=1))
        assert "consolidated" not in stats[profile.active_topics[0].id] and usage["calls"] == 0
        disabled = replace(settings, insights=replace(settings.insights, enabled=False))
        assert update_insights(db, disabled, profile, {}, TODAY) == ({}, {}, usage)


def test_insight_settings_are_validated(isolated_home):
    (isolated_home / "alice" / "settings.yaml").write_text("insights: {saturation_floor: 2}\n")
    with pytest.raises(ConfigError, match=r"insights\.saturation_floor must be between 0 and 1"):
        load_settings(credentials=False)
    (isolated_home / "alice" / "settings.yaml").write_text("insights: {max_sent: 0}\n")
    with pytest.raises(ConfigError, match=r"insights\.max_sent"):
        load_settings(credentials=False)


# The daily run: a repeat is withheld, does not fill its slot, and is listed.

def test_a_repeat_is_withheld_and_its_slot_tries_the_next_spare(monkeypatch):
    from paperglean.daily import open_run, plan_round, screen_candidates
    from paperglean.insights import TopicInsights

    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = load_settings()
    loaded = load_profile(FIXTURES / "profile_with_seeds.yaml", settings.gate)
    profile = replace(loaded, topics=(loaded.active_topics[0],), paths={"interest": True, "explore": False},
                      quotas={"interest": {"arxiv": 1}, "explore": {}})
    monkeypatch.setattr("paperglean.daily.extract_paper",
                        lambda _db, _http, _settings, paper_id: Extraction(paper_id=paper_id,
                                                                            method=ExtractionMethod.HTML))
    sent = []

    def screen(paper, _extraction, _profile, _settings, *, insights=(), insight_topic=None):
        sent.append([item.id for item in insights])
        relation = "repeat" if paper.title == "First" else "new"
        output = {**OUTPUT, "insight": {"statement": f"{paper.title}.", "relation": relation,
                                        "known_id": 7 if relation == "repeat" else None, "difference": ""}}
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
        known = TopicInsights(TOPIC, "Topic", [_insight(7, facet=3)])
        screen_candidates(run, candidates, plan, {TOPIC: known})
        entry = run.stats.queues[f"interest.arxiv/{TOPIC}"]
        assert (entry.screened, entry.cards, entry.rejected_repeat) == (2, 1, 1)
        assert sent == [[7], [7]]
        [withheld] = withheld_report(db)
        assert (withheld["title"], withheld["withheld"], withheld["known_insight"]["id"]) == ("First", "repeat", 7)
        assert withheld["paper_insight"] == "First."
        assert db.get_paper(candidates[0].paper_id).status == Status.REJECTED


def test_cards_show_which_known_insight_a_new_setting_extends():
    settings = load_settings()
    profile = load_profile(FIXTURES / "profile_with_seeds.yaml", settings.gate)
    with Database(":memory:") as db:
        _card(db, "Base", card_no=1)
        grow(db, TOPIC, TODAY)
        [base] = db.insights(TOPIC)
        _card(db, "Variant", card_no=2, label="new_setting", insight_id=base.id, read=False)
        db.finish_run(db.start_run("daily"), stats={"run_date": TODAY.isoformat(), "queues": {}})
        cards = {card["title"]: card for card in read_cards(db, profile, TODAY)["cards"]}
        assert cards["Base"]["insight"] is None
        assert cards["Variant"]["insight"] == {
            "relation": "new_setting", "statement": "Variant insight.", "extends": "The central claim.",
            "difference": "In a new setting.",
        }
        assert cards["Variant"]["feedback"]["seen_enough"] is None
        report = insight_report(db, profile)
        assert report[0]["insights"][0]["statement"] == "The central claim."


# Facets: saturation and rest feed the allocation.

def test_a_resting_facet_takes_no_picks_and_factors_are_recorded():
    from paperglean.facets import update_facets
    from paperglean.gate import GateModels, _TopicModel
    from paperglean.models import PoolScore
    from paperglean.select import select_candidates

    settings = _settings()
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
        for axis, count in ((0, 20), (1, 20)):
            for index in range(count):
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
        first, second = (topic_facets.facet_of[ids[0]], topic_facets.facet_of[ids[20]])
        scores = [PoolScore(paper_id=paper_id, gate_score=0.9 if paper_id in ids[:20] else 0.5,
                            topic_scores={topic_id: 0.9 if paper_id in ids[:20] else 0.5}, gate_model_version="v")
                  for paper_id in ids]
        picks = select_candidates(db, settings, profile, scores, TODAY, facets=facets,
                                  facet_factors={topic_id: {first: 0.0, second: 1.0}})
        assert all(topic_facets.facet_of[candidate.paper_id] == second for candidate in picks)
        assert picks[0].selection["facet"]["weight_factor"] == 1.0
