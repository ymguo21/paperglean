"""Diversity labels: one sentence per screened paper of a topic, stating the insight of its main claim.

Select lowers a paper's score for every card the reader already had with the same label, so what matters most is
that labels stay consistent over time. Hence:

- Each topic has a label table that only grows. A label has a statement, an inclusion criterion and one example
  (the claim of the first paper that received it); none of them is ever rewritten. A paper, once labelled in a
  topic, is never labelled again there.
- The first table comes from one call: when a topic has no labels yet, one call reads the claims of its newest
  papers, up to `diversity.first_table_size`, and returns the whole table with each paper's label.
- Every later paper is assigned against the table: one call takes the table (a stable prefix the provider can
  cache) and a batch of new papers in date order, and returns an existing label or a proposed new one for each
  paper. A proposed new label is adopted at once; the instructions ask for an existing label when torn.
- Upkeep merges only: on its rhythm, one call may name pairs of labels that state the same insight, and the newer
  one is merged into the older (its papers then count under the older one).
- An audit relabels a sample of labelled papers against the table on its rhythm, stores nothing but the share that
  got the same label, and `paperglean labels audit` and `paperglean status` show it.

The module's surface is `DiversityLabels`, the Diversity attribute Select uses (docs/development/attributes.md):
`update` labels a daily run's new papers, and `labels` and `shown` give Select each paper's label and the cards shown
per label. The reports back `paperglean labels`. With `diversity.enabled` off, `load_attributes` uses no labels.
"""

import logging
import random
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, TypeVar

from jsonschema import Draft202012Validator, ValidationError

from paperglean.attributes.base import Diversity, Label, RunContext
from paperglean.config import ConfigError, Settings
from paperglean.diversity_prompts import (
    ASSIGN_INSTRUCTIONS,
    ASSIGN_SCHEMA,
    FIRST_TABLE_INSTRUCTIONS,
    FIRST_TABLE_SCHEMA,
    NEW,
    UPKEEP_INSTRUCTIONS,
    UPKEEP_SCHEMA,
    Assignment,
    assign_input,
    check_assignment,
    check_first_table,
    check_upkeep,
    first_table_input,
    paper_text,
    table_text,
)
from paperglean.llm import LLMError, LLMOutputError, LLMRequest, LLMSession, Usage, open_llm
from paperglean.profile import Profile, Topic
from paperglean.store.db import Database
from paperglean.store.records import DiversityLabel

logger = logging.getLogger(__name__)
T = TypeVar("T")


class CallFailed(RuntimeError):
    """A labelling, upkeep or audit call failed, or its reply stayed invalid after the retries."""

    def __init__(self, message: str, *, transient: bool = False):
        super().__init__(message)
        self.transient = transient


def _usage() -> dict[str, int]:
    return {"calls": 0, "tokens_in": 0, "tokens_cached": 0, "tokens_out": 0}


class Caller:
    """Make checked structured calls on one session, retrying invalid replies, and count every call and token."""

    def __init__(self, session: LLMSession, settings: Settings, usage: dict[str, int] | None = None):
        self.session = session
        self.effort = settings.llm.reasoning.effort
        self.attempts = 1 + settings.llm.invalid_output_retries
        self.usage = usage if usage is not None else _usage()

    def _add(self, used: Usage) -> None:
        self.usage["tokens_in"] += used.input_tokens
        self.usage["tokens_cached"] += used.cached_tokens
        self.usage["tokens_out"] += used.output_tokens

    def call(
        self, name: str, instructions: str, text: str, schema: Mapping[str, Any], check: Callable[[Any], T],
    ) -> T:
        validator = Draft202012Validator(schema)
        request = LLMRequest(name=name, instructions=instructions, input=text, schema=schema, effort=self.effort)
        for attempt in range(self.attempts):
            self.usage["calls"] += 1
            try:
                try:
                    result = self.session.complete(request)
                except LLMError as exc:
                    self._add(exc.usage)
                    raise
                self._add(result.usage)
                validator.validate(result.output)
                return check(result.output)
            except (LLMError, ValidationError, ValueError, KeyError, TypeError, AttributeError) as exc:
                failed = isinstance(exc, LLMError) and not isinstance(exc, LLMOutputError)
                detail = str(exc) if isinstance(exc, LLMError) else type(exc).__name__
                if type(exc) is ValueError:  # our own checks: the message names the rule, never the reply
                    detail += f": {exc}"
                if failed or attempt + 1 == self.attempts:
                    raise CallFailed(f"{name}: {detail}", transient=failed and exc.transient) from None
                logger.warning("Retrying an invalid %s reply (%s)", name, detail)
        raise AssertionError("a call needs at least one attempt")


def _roots(labels: Iterable[DiversityLabel]) -> dict[int, int]:
    """Every label id of a topic, merged ones included: the active label it stands for now."""
    into = {label.id: label.merged_into for label in labels}
    roots = {}
    for label_id in into:
        root, seen = label_id, set()
        while into.get(root) is not None and root not in seen:
            seen.add(root)
            root = into[root]
        roots[label_id] = root
    return roots


def _vote_text(vote: int | str) -> str:
    return NEW if vote == NEW else f"L{vote}"


@dataclass(frozen=True)
class _Paper:
    paper_id: int
    claim: str
    gist: str


def _papers(db: Database, paper_ids: Iterable[int]) -> tuple[list[_Paper], int]:
    """The screened papers among `paper_ids` with a claim or gist, in date order, and how many had neither."""
    papers, unusable = [], 0
    for row in db.labelling_texts(paper_ids):
        claim, gist = paper_text(row["output"])
        if claim or gist:
            papers.append(_Paper(row["paper_id"], claim, gist))
        else:
            unusable += 1
    return papers, unusable


def _table(topic: Topic, labels: Sequence[DiversityLabel], papers: Mapping[int, int] | None = None) -> str:
    return table_text(topic.name, topic.description, labels, papers)


def _assign(caller: Caller, topic: Topic, labels: Sequence[DiversityLabel], papers: Sequence[_Paper]) -> Assignment:
    ids = {label.id for label in labels}
    return caller.call(
        "diversity_labels", ASSIGN_INSTRUCTIONS,
        assign_input(_table(topic, labels), [(paper.claim, paper.gist) for paper in papers]),
        ASSIGN_SCHEMA, lambda output: check_assignment(output, len(papers), ids),
    )


def first_table(
    db: Database, caller: Caller, topic: Topic, papers: Sequence[_Paper], today: date, stats: dict[str, Any],
) -> None:
    """Make a topic's first labels from one call over `papers`; adds to `labelled`, `new_labels` and `unlabelled` in
    `stats`. A failed call raises CallFailed and stores nothing."""
    labels = caller.call(
        "diversity_first_table", FIRST_TABLE_INSTRUCTIONS,
        first_table_input(topic.name, topic.description, [(paper.claim, paper.gist) for paper in papers]),
        FIRST_TABLE_SCHEMA, lambda output: check_first_table(output, len(papers)),
    )
    with db.transaction():
        for proposal, example, members in labels:
            label_id = db.add_diversity_label(
                topic.id, statement=proposal.statement, criterion=proposal.criterion,
                example=papers[example].claim or papers[example].gist, example_paper_id=papers[example].paper_id,
                day=today,
            )
            for index in members:
                db.assign_diversity_label(topic.id, papers[index].paper_id, label_id, how="first_table", day=today)
    stats["labelled"] += len(papers)
    stats["unlabelled"] -= len(papers)
    stats["new_labels"] += len(labels)


def label_batch(
    db: Database, caller: Caller, topic: Topic, batch: Sequence[_Paper], today: date, stats: dict[str, Any],
) -> None:
    """Assign one batch against the topic's table, adopting proposed new labels; adds to `labelled`, `new_labels` and
    `unlabelled` in `stats`. A failed call raises CallFailed and labels nothing."""
    labels = db.diversity_labels(topic.id)
    reply = _assign(caller, topic, labels, batch)
    created: dict[str, int] = {}
    with db.transaction():
        for index, paper in enumerate(batch, 1):
            choice = reply.choices[f"P{index}"]
            how = "assigned"
            if not isinstance(choice, int):
                if choice not in created:
                    proposal = reply.proposals[choice]
                    created[choice] = db.add_diversity_label(
                        topic.id, statement=proposal.statement, criterion=proposal.criterion,
                        example=paper.claim or paper.gist, example_paper_id=paper.paper_id, day=today,
                    )
                choice, how = created[choice], "new"
            db.assign_diversity_label(topic.id, paper.paper_id, choice, how=how, day=today)
    stats["labelled"] += len(batch)
    stats["unlabelled"] -= len(batch)
    stats["new_labels"] += len(created)


def label_papers(
    db: Database, settings: Settings, caller: Caller, topic: Topic, paper_ids: Iterable[int], today: date,
) -> dict[str, Any]:
    """Label the topic's unlabelled papers among `paper_ids`.

    A topic without labels first gets its table from one call over its newest papers, up to
    `diversity.first_table_size`; the papers left over and all later ones are assigned batch by batch in date order.
    Returns labelled, new_labels, unlabelled (left for a later run), unusable (no claim or gist) and, when a call
    failed, failed and transient.
    """
    done = db.diversity_assignments(topic.id)
    papers, unusable = _papers(db, set(paper_ids) - set(done))
    stats: dict[str, Any] = {"labelled": 0, "new_labels": 0, "unlabelled": len(papers), "unusable": unusable}
    size = settings.diversity.batch_size
    try:
        if papers and not db.diversity_labels(topic.id, merged=True):
            split = max(0, len(papers) - settings.diversity.first_table_size)
            first_table(db, caller, topic, papers[split:], today, stats)
            papers = papers[:split]
        for start in range(0, len(papers), size):
            label_batch(db, caller, topic, papers[start:start + size], today, stats)
    except CallFailed as exc:
        stats.update(failed=str(exc), transient=exc.transient)
        logger.warning("Stopped labelling %s: %s", topic.id, exc)
    return stats


def _due(db: Database, topic_id: str, kind: str, days: int, today: date) -> bool:
    """Whether an upkeep call or an audit is due: `days` after the last one, or after the topic's first label."""
    if not days:
        return False
    checks = db.diversity_checks(topic_id, kind)
    if checks:
        since = date.fromisoformat(checks[0]["run_on"])
    else:
        labels = db.diversity_labels(topic_id, merged=True)
        if not labels:
            return False
        since = date.fromisoformat(min(label.created_on for label in labels))
    return since + timedelta(days=days) <= today


def _paper_counts(db: Database, topic_id: str, roots: Mapping[int, int]) -> Counter:
    return Counter(roots[label] for label in db.diversity_assignments(topic_id).values())


def upkeep_due(db: Database, settings: Settings, topic_id: str, today: date) -> bool:
    """Due on the upkeep rhythm when the topic has two labels or more and a label was added since the last call."""
    labels = db.diversity_labels(topic_id)
    if len(labels) < 2 or not _due(db, topic_id, "upkeep", settings.diversity.upkeep_days, today):
        return False
    checks = db.diversity_checks(topic_id, "upkeep")
    return not checks or max(label.id for label in labels) > checks[0]["detail"].get("last_label", 0)


def run_upkeep(db: Database, caller: Caller, topic: Topic, today: date) -> int:
    """One call that may merge pairs of labels stating the same insight; returns the number of merges."""
    labels = db.diversity_labels(topic.id)
    roots = _roots(db.diversity_labels(topic.id, merged=True))
    start = dict(caller.usage)
    pairs = caller.call(
        "diversity_upkeep", UPKEEP_INSTRUCTIONS, _table(topic, labels, _paper_counts(db, topic.id, roots)),
        UPKEEP_SCHEMA, lambda output: check_upkeep(output, {label.id for label in labels}),
    )
    with db.transaction():
        for merged, kept in pairs:
            db.merge_diversity_label(merged, kept, day=today)
        db.add_diversity_check(
            topic.id, "upkeep", day=today, labels=len(labels), merges=len(pairs),
            usage={key: caller.usage[key] - start[key] for key in start},
            detail={"last_label": max(label.id for label in labels), "merged": [list(pair) for pair in pairs]},
        )
    return len(pairs)


def run_audit(
    db: Database, settings: Settings, caller: Caller, topic: Topic, today: date, *, sample: int | None = None,
    seed: str | None = None,
) -> dict[str, Any]:
    """Relabel a random sample of the topic's labelled papers against its table, without storing the labels, and
    record the share that got the label they have. A paper whose claim is a label's example is marked, since the
    table shows it."""
    assignments = db.diversity_assignments(topic.id)
    every = db.diversity_labels(topic.id, merged=True)
    roots = _roots(every)
    examples = {label.example_paper_id for label in every}
    size = min(sample or settings.diversity.audit_sample, len(assignments))
    chosen = random.Random(seed or f"{topic.id}:{today.isoformat()}").sample(sorted(assignments), size)
    papers, _ = _papers(db, chosen)
    labels = db.diversity_labels(topic.id)
    start = dict(caller.usage)
    results = []
    step = settings.diversity.batch_size
    for offset in range(0, len(papers), step):
        batch = papers[offset:offset + step]
        reply = _assign(caller, topic, labels, batch)
        for key, paper in enumerate(batch, 1):
            vote = reply.vote(f"P{key}")
            results.append({
                "paper_id": paper.paper_id, "label": roots[assignments[paper.paper_id]], "got": _vote_text(vote),
                "example": paper.paper_id in examples,
            })
    same = sum(item["got"] == f"L{item['label']}" for item in results)
    with db.transaction():
        db.add_diversity_check(
            topic.id, "audit", day=today, labels=len(labels), sample=len(results), same=same,
            usage={key: caller.usage[key] - start[key] for key in start}, detail={"papers": results},
        )
    return _audit_entry({"run_on": today.isoformat(), "labels": len(labels), "sample": len(results), "same": same,
                         "detail": {"papers": results}})


def _audit_entry(check: Mapping[str, Any]) -> dict[str, Any]:
    papers = check["detail"].get("papers", [])
    others = [item for item in papers if not item["example"]]
    share = check["same"] / check["sample"] if check["sample"] else None
    same_others = sum(item["got"] == f"L{item['label']}" for item in others)
    return {
        "date": check["run_on"], "labels": check["labels"], "sample": check["sample"], "same": check["same"],
        "share": round(share, 3) if share is not None else None,
        "share_without_examples": round(same_others / len(others), 3) if others else None,
        "proposed_new": sum(item["got"] == NEW for item in papers),
    }


def update_topic(
    db: Database, settings: Settings, caller: Caller, topic: Topic, paper_ids: Iterable[int], today: date,
) -> dict[str, Any]:
    """Label the topic's unlabelled papers among `paper_ids` (its Reserve and published cards), then run upkeep and
    the audit when due. Returns the topic's statistics for the run."""
    start = dict(caller.usage)
    stats = label_papers(db, settings, caller, topic, paper_ids, today)
    stats["merges"] = 0
    if not stats.get("transient"):
        try:
            if upkeep_due(db, settings, topic.id, today):
                stats["merges"] = run_upkeep(db, caller, topic, today)
            if _due(db, topic.id, "audit", settings.diversity.audit_days, today) and db.diversity_assignments(topic.id):
                stats["audit"] = run_audit(db, settings, caller, topic, today)
        except CallFailed as exc:
            logger.warning("Skipped Diversity upkeep or audit of %s: %s", topic.id, exc)
            stats.setdefault("failed", str(exc))
    stats["labels"] = len(db.diversity_labels(topic.id))
    stats.update({key: caller.usage[key] - start[key] for key in start})
    return stats


def update_diversity(
    db: Database, settings: Settings, profile: Profile, today: date, *,
    reserve: Mapping[str, Iterable[int]] | None = None, cards: Mapping[str, Iterable[int]] | None = None,
) -> dict[str, Any]:
    """The Diversity work of a daily run: for each active topic, label its unlabelled Reserve papers and published
    cards (`reserve` and `cards`, paper ids by topic id; without `cards`, the topic's published Interest cards),
    and run upkeep and the audit when due.

    Returns {"topics": {topic id: statistics}, "llm": calls and tokens}; {"enabled": False} when labelling is off,
    and {"skipped": reason} when no LLM is configured. Papers a failed call left unlabelled wait for the next run.
    """
    if not settings.diversity.enabled:
        return {"enabled": False}
    reserve = reserve or {}
    try:
        session = open_llm(settings)
    except (ConfigError, LLMError) as exc:
        logger.warning("Skipped Diversity labels: %s", exc)
        return {"skipped": str(exc), "llm": _usage()}
    usage = _usage()
    topics = {}
    with session:
        caller = Caller(session, settings, usage)
        for topic in profile.active_topics:
            published = _cards(db, topic.id) if cards is None else cards.get(topic.id, ())
            topics[topic.id] = update_topic(db, settings, caller, topic, {*reserve.get(topic.id, ()), *published},
                                            today)
    return {"topics": topics, "llm": usage}


@dataclass
class TopicLabels:
    """What Select reads for one topic: each labelled paper's active label, and per label the cards the reader has
    been shown. `record_shown` counts a card selected in this run, so n grows across the topic's slots."""

    topic_id: str
    labels: dict[int, DiversityLabel] = field(default_factory=dict)
    paper_label: dict[int, int] = field(default_factory=dict)
    shown: Counter = field(default_factory=Counter)

    def label_of(self, paper_id: int) -> int | None:
        return self.paper_label.get(paper_id)

    def n(self, paper_id: int) -> int:
        """Cards already shown in the topic with the paper's label; 0 for an unlabelled paper."""
        label = self.paper_label.get(paper_id)
        return 0 if label is None else self.shown[label]

    def record_shown(self, paper_id: int) -> None:
        label = self.paper_label.get(paper_id)
        if label is not None:
            self.shown[label] += 1


def topic_labels(db: Database, settings: Settings, topic_id: str, cards: Iterable[int] | None = None) -> TopicLabels:
    """The topic's labels for Select; empty (every paper unlabelled) when `diversity.enabled` is off."""
    if not settings.diversity.enabled:
        return TopicLabels(topic_id)
    every = db.diversity_labels(topic_id, merged=True)
    roots = _roots(every)
    return TopicLabels(
        topic_id,
        labels={label.id: label for label in every if label.merged_into is None},
        paper_label={paper: roots[label] for paper, label in db.diversity_assignments(topic_id).items()},
        shown=_shown(db, topic_id, roots, cards),
    )


def _cards(db: Database, topic_id: str) -> list[int]:
    """The topic's published Interest cards, oldest first: what a daily run passes as `ctx.cards`."""
    return db.topic_card_ids([topic_id])[topic_id]


def _shown(db: Database, topic_id: str, roots: Mapping[int, int], cards: Iterable[int] | None) -> Counter:
    """Cards shown per active label, of `cards` (default: the topic's published Interest cards)."""
    cards = _cards(db, topic_id) if cards is None else cards
    assigned = db.diversity_assignments(topic_id)
    return Counter(roots[assigned[paper]] for paper in cards if paper in assigned)


def _topics(profile: Profile, topic_id: str | None) -> list[Topic]:
    topics = [topic for topic in profile.active_topics if topic_id is None or topic.id == topic_id]
    if topic_id is not None and not topics:
        raise ValueError(f"Unknown or inactive topic: {topic_id}")
    return topics


def label_report(db: Database, profile: Profile, topic_id: str | None = None) -> list[dict[str, Any]]:
    """Each active topic's labels (or one topic's), most papers first, each with its papers and the cards shown;
    then the labels merged into others."""
    report = []
    for topic in _topics(profile, topic_id):
        every = db.diversity_labels(topic.id, merged=True)
        roots = _roots(every)
        papers: dict[int, list[dict]] = {}
        for row in db.diversity_paper_rows(topic.id):
            papers.setdefault(roots[row["label_id"]], []).append({
                "paper_id": row["paper_id"], "title": row["title"], "date": row["paper_date"],
                "card": f"{row['run_date']}/{row['card_no']}" if row["card_no"] is not None else None,
                "labelled_on": row["assigned_on"], "how": row["how"],
            })
        active = [label for label in every if label.merged_into is None]
        active.sort(key=lambda label: (-len(papers.get(label.id, [])), label.id))
        report.append({
            "topic_id": topic.id, "topic": topic.name, "labels": [
                {"id": label.id, "statement": label.statement, "criterion": label.criterion,
                 "example": label.example, "created_on": label.created_on,
                 "cards_shown": sum(item["card"] is not None for item in papers.get(label.id, [])),
                 "papers": papers.get(label.id, [])}
                for label in active
            ],
            "merged": [
                {"id": label.id, "statement": label.statement, "into": roots[label.id], "on": label.merged_on}
                for label in every if label.merged_into is not None
            ],
        })
    return report


def audit_report(db: Database, profile: Profile, topic_id: str | None = None) -> list[dict[str, Any]]:
    """Each active topic's audits (or one topic's), newest first, and its upkeep calls."""
    return [
        {
            "topic_id": topic.id, "topic": topic.name,
            "audits": [_audit_entry(check) for check in db.diversity_checks(topic.id, "audit")],
            "upkeep": [
                {"date": check["run_on"], "labels": check["labels"], "merges": check["merges"]}
                for check in db.diversity_checks(topic.id, "upkeep")
            ],
        }
        for topic in _topics(profile, topic_id)
    ]


def diversity_status(db: Database, profile: Profile) -> dict[str, Any]:
    """Per active topic: labels, labelled papers, and the last audit's share; for `paperglean status`."""
    status = {}
    for topic in profile.active_topics:
        audits = db.diversity_checks(topic.id, "audit")
        status[topic.id] = {
            "labels": len(db.diversity_labels(topic.id)),
            "labelled_papers": len(db.diversity_assignments(topic.id)),
            "last_audit": _audit_entry(audits[0]) if audits else None,
        }
    return status


class DiversityLabels(Diversity):
    """The Diversity attribute: each paper's label in its topic, and the cards the topic has shown per label."""

    def update(self, ctx: RunContext) -> dict[str, Any]:
        """Label the Reserve and published cards of every active topic; upkeep and the audit when due."""
        return update_diversity(
            ctx.db, ctx.settings, ctx.profile, ctx.run_date, reserve=ctx.reserve,
            cards=ctx.cards if ctx.cards else None,
        )

    def labels(self, ctx: RunContext, topic_id: str, paper_ids: Sequence[int]) -> dict[int, Label]:
        state = topic_labels(ctx.db, ctx.settings, topic_id)
        return {
            paper: Label(label, state.labels[label].statement)
            for paper in paper_ids if (label := state.label_of(paper)) is not None
        }

    def shown(self, ctx: RunContext, topic_id: str) -> dict[int, int]:
        cards = ctx.cards.get(topic_id) if ctx.cards else None
        return dict(topic_labels(ctx.db, ctx.settings, topic_id, cards).shown)
