"""Interest from similar Cards on both paths: validated for each Interest Topic on its own, and for Explore as a whole."""

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from paperglean.attributes.base import Interest, InterestScore, RunContext
from paperglean.interest_settings import InterestSettings
from paperglean.models import Path as CardPath
from paperglean.paths import user_paths
from paperglean.store.encoding import utc_now

NEIGHBOURS = 10
SIMILARITY_POWER = 2
PRIOR_STRENGTH = 2
INTEREST_PATH_CAP = 4
CV_FOLDS = 5
CV_REPEATS = 5
STORE_VERSION = 2
SIMILARITY_ENTRIES = 1_000_000


class Outcome(StrEnum):
    POSITIVE = "positive"
    WEAK_NEGATIVE = "weak_negative"
    NEGATIVE = "negative"


@dataclass(frozen=True)
class Example:
    paper_id: int
    path: CardPath
    group: str | None
    outcome: Outcome
    weight: float

    @property
    def label(self) -> int:
        return int(self.outcome == Outcome.POSITIVE)


def card_outcome(*, read: bool, interest: int | None, deep_marked: bool) -> Outcome | None:
    """An explicit Interest rating takes precedence over read and deep marks."""
    if interest is not None:
        if interest >= 4:
            return Outcome.POSITIVE
        return Outcome.NEGATIVE if interest <= 2 else None
    if deep_marked:
        return Outcome.POSITIVE
    return Outcome.WEAK_NEGATIVE if read else None


def _group(kind: str | None) -> str:
    return "near" if kind in ("core", "adjacent") else "far"


def topic_gate(counts: Mapping[str, int], auc: float | None, config: InterestSettings, gate: float) -> str | None:
    """Why a Topic's Slots do not rank by Interest, as a phrase that follows the Topic ("the Topic needs ..."), or None
    when they do.

    `counts` are the outcomes of the Cards the Topic's Slots picked (`positive`, `weak_negative`, `negative`); `auc` is
    its own cross-validated within-Topic AUC. It needs `min_examples` Cards of each class and an AUC of `gate` or more.
    """
    engaged = counts.get(Outcome.POSITIVE, 0)
    not_engaged = sum(counts.values()) - engaged
    if not config.enabled:
        return "is not ranked while interest.enabled is false"
    if min(engaged, not_engaged) < config.min_examples:
        return (
            f"needs {config.min_examples} engaged and {config.min_examples} not-engaged cards "
            f"(has {engaged} and {not_engaged})"
        )
    if auc is None:
        return "has no cross-validated AUC yet"
    if auc < gate:
        return f"has a validation AUC of {auc:.3f}, under select.min_interest_auc {gate:g}"
    return None


def _examples(ctx: RunContext, kinds: Mapping[int, str]) -> list[Example]:
    found = []
    for card in ctx.db.interest_feedback(until=ctx.run_date):
        outcome = card_outcome(read=card["read"], interest=card["interest"], deep_marked=card["deep_marked"])
        if outcome is not None:
            path = CardPath(card["path"])
            group = card["topic"] if path == CardPath.INTEREST else _group(kinds.get(card["paper_id"]))
            found.append(Example(card["paper_id"], path, group, outcome, getattr(ctx.settings.interest, outcome)))
    return found


class InterestEvidence:
    """An immutable set of feedback Cards, built from all Cards or one cross-validation fold."""

    def __init__(self, examples: Sequence[Example]):
        self.examples = examples
        self.interest = np.array([item.path == CardPath.INTEREST for item in examples], dtype=bool)
        self.labels = np.array([item.label for item in examples])
        self.weights = np.array([item.weight for item in examples])
        self.totals: dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(2))
        for item in examples:
            self.totals[item.path, item.group][item.label] += item.weight

    def prior(self, path: CardPath, group: str | None) -> float:
        neg, pos = self.totals.get((path, group), (0.0, 0.0))
        alpha, beta = (1.0, 1.0) if path == CardPath.INTEREST else (2.0 if group == "near" else 1.0, 2.0)
        return float((alpha + pos) / (alpha + beta + pos + neg))

    @staticmethod
    def _nearest(similarity: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nearest = np.argsort(-similarity, axis=1, kind="stable")[:, :NEIGHBOURS]
        evidence = np.take_along_axis(similarity, nearest, axis=1) ** SIMILARITY_POWER * weights[nearest]
        return (evidence * labels[nearest]).sum(axis=1), evidence.sum(axis=1)

    def predict(self, similarity: np.ndarray, path: CardPath, group: str | None) -> list[InterestScore]:
        """Score rows against these Cards, given their pool-centred cosine similarities."""
        prior = self.prior(path, group)
        similarity = np.clip(similarity, 0, 1)
        if path == CardPath.INTEREST:
            pos, total = self._nearest(similarity, self.labels, self.weights)
        else:
            interest = self.interest
            pos, total = self._nearest(similarity[:, ~interest], self.labels[~interest], self.weights[~interest])
            extra_pos, extra_total = self._nearest(similarity[:, interest], self.labels[interest], self.weights[interest])
            scale = INTEREST_PATH_CAP / np.maximum(INTEREST_PATH_CAP, extra_total)
            pos += scale * extra_pos
            total += scale * extra_total
        estimated = (PRIOR_STRENGTH * prior + pos) / (PRIOR_STRENGTH + total)
        return [InterestScore(float(value), prior, float(weight)) for value, weight in zip(estimated, total, strict=True)]

    def predict_rows(
        self, rows: np.ndarray, card_rows: np.ndarray, path: CardPath, group: str | None,
    ) -> list[InterestScore]:
        chunk = max(1, SIMILARITY_ENTRIES // max(len(card_rows), 1))
        return [
            value
            for start in range(0, len(rows), chunk)
            for value in self.predict(rows[start:start + chunk] @ card_rows.T, path, group)
        ]


class InterestModel:
    """Score any paper given a run's pool-centred rows, Cluster kinds and feedback."""

    def __init__(
        self, rows: Mapping[int, np.ndarray], kinds: Mapping[int, str], examples: Sequence[Example], dimensions: int,
    ):
        self.rows = rows
        self.kinds = kinds
        self.evidence = InterestEvidence(examples)
        self._zero = np.zeros(dimensions, dtype=np.float32)
        self._card_rows = self._matrix([example.paper_id for example in examples])

    @classmethod
    def from_context(cls, ctx: RunContext) -> "InterestModel":
        kinds = {
            paper_id: ctx.cluster_kinds[cluster_id]
            for paper_id, cluster_id in ctx.clusters.items() if cluster_id in ctx.cluster_kinds
        }
        return cls(ctx.pool_rows, kinds, _examples(ctx, kinds), ctx.settings.embedding.dimensions)

    def _matrix(self, paper_ids: Sequence[int]) -> np.ndarray:
        if not len(paper_ids):
            return np.empty((0, len(self._zero)), dtype=self._zero.dtype)
        return np.stack([self.rows.get(paper_id, self._zero) for paper_id in paper_ids])

    def scores(self, paper_ids: Sequence[int], topic_id: str | None = None) -> dict[int, InterestScore]:
        """Scores in one Topic's space of Interest priors, or using Explore priors when `topic_id` is None."""
        groups = defaultdict(list)
        for paper_id in dict.fromkeys(paper_ids):
            group = topic_id if topic_id is not None else _group(self.kinds.get(paper_id))
            groups[group].append(paper_id)
        path = CardPath.EXPLORE if topic_id is None else CardPath.INTEREST
        scores = {}
        for group, ids in groups.items():
            values = self.evidence.predict_rows(self._matrix(ids), self._card_rows, path, group)
            scores.update(zip(ids, values, strict=True))
        return scores

    def _cv_auc(self, path: CardPath) -> tuple[float | None, float | None, dict[str | None, float]]:
        """Pooled and same-fold, same-group AUC, and for Interest each group's own same-fold AUC. Each fold keeps all
        Cards of the other path."""
        items = self.evidence.examples
        own = np.flatnonzero(self.evidence.interest == (path == CardPath.INTEREST))
        other = np.flatnonzero(self.evidence.interest != (path == CardPath.INTEREST))
        labels = self.evidence.labels[own]
        engaged = int(labels.sum())
        folds = min(CV_FOLDS, engaged, len(own) - engaged)
        if folds < 2:
            return None, None, {}
        rows = self._card_rows[own]
        overall, concordant, pairs = [], 0.0, 0
        by_group: dict[str | None, list[float]] = defaultdict(lambda: [0.0, 0])
        for repeat in range(CV_REPEATS):
            predictions = np.empty(len(own))
            splitter = StratifiedKFold(folds, shuffle=True, random_state=repeat)
            for train, test in splitter.split(own, labels):
                evidence_indices = np.sort(np.concatenate((own[train], other)))
                evidence = InterestEvidence([items[index] for index in evidence_indices])
                card_rows = self._card_rows[evidence_indices]
                groups = defaultdict(list)
                for index in test:
                    groups[items[own[index]].group].append(index)
                for group, indices in groups.items():
                    values = evidence.predict_rows(rows[indices], card_rows, path, group)
                    predictions[indices] = [score.value for score in values]
                comparisons = groups.items() if path == CardPath.INTEREST else [(None, test)]
                for group, members in comparisons:
                    indices = np.asarray(members)
                    pos = predictions[indices[labels[indices] == 1]]
                    neg = predictions[indices[labels[indices] == 0]]
                    agree = float((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum())
                    concordant += agree
                    pairs += len(pos) * len(neg)
                    if path == CardPath.INTEREST:
                        by_group[group][0] += agree
                        by_group[group][1] += len(pos) * len(neg)
            overall.append(roc_auc_score(labels, predictions))
        return float(np.mean(overall)), float(concordant / pairs) if pairs else None, {
            group: c / p for group, (c, p) in by_group.items() if p
        }

    def _topic_report(self, ctx: RunContext, items: Sequence[Example], aucs: Mapping[str | None, float]) -> dict:
        """Each active Topic's own validation: the outcomes of the Cards its Slots picked, its same-fold AUC, whether its
        Slots rank by Interest (`ranked`) and, when not, why."""
        gate = ctx.settings.select.min_interest_auc
        if ctx.profile is not None:
            topics = [topic.id for topic in ctx.profile.active_topics]
        else:
            topics = sorted({item.group for item in items if item.group is not None})
        result = {}
        for topic_id in topics:
            own = [item for item in items if item.group == topic_id]
            counts = {outcome.value: sum(item.outcome == outcome for item in own) for outcome in Outcome}
            auc = aucs.get(topic_id)
            reason = topic_gate(counts, auc, ctx.settings.interest, gate)
            result[topic_id] = {"examples": counts, "cv_auc": auc, "ranked": reason is None, "reason": reason}
        return result

    def report(self, ctx: RunContext) -> dict[str, Any]:
        """Interest and Explore validation and the older statistics keys consumed by status."""
        config = ctx.settings.interest
        report = {}
        for path in CardPath.INTEREST, CardPath.EXPLORE:
            items = [item for item in self.evidence.examples if item.path == path]
            counts = {outcome.value: sum(item.outcome == outcome for item in items) for outcome in Outcome}
            engaged = counts[Outcome.POSITIVE]
            not_engaged = len(items) - engaged
            enough = min(engaged, not_engaged) >= config.min_examples
            overall, within, by_group = self._cv_auc(path)
            if not config.enabled:
                reason = "interest.enabled is false"
            elif not enough:
                reason = (
                    f"needs {config.min_examples} engaged and {config.min_examples} not-engaged cards "
                    f"(has {engaged} and {not_engaged})"
                )
            else:
                reason = None
            prefix = "" if path == CardPath.INTEREST else "explore_"
            report.update({
                f"{prefix}state": "ready" if reason is None else "prior",
                f"{prefix}examples": {**counts, "without_vector": sum(item.paper_id not in self.rows for item in items)},
                f"{prefix}reason": reason,
                f"{prefix}cv_auc": overall if path == CardPath.INTEREST else within,
            })
            if path == CardPath.INTEREST:
                # The pooled figures describe the whole path; each Topic is ranked by Interest on its own (`by_topic`).
                report["cv_auc_within_topic"] = within
                report["topics"] = len({item.group for item in items if item.group is not None})
                report["by_topic"] = self._topic_report(ctx, items, by_group)
            else:
                report["explore_validated"] = (
                    reason is None and within is not None and within >= ctx.settings.select.min_interest_auc
                )
        return {
            **report, "min_examples": config.min_examples,
            "weights": {outcome.value: getattr(config, outcome.value) for outcome in Outcome},
            "components": None,
        }


def _save_report(report: dict[str, Any], path: Path) -> None:
    content = json.dumps({"version": STORE_VERSION, "report": {"trained_at": utc_now(), **report}})
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            tmp.write(content)
            tmp.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def interest_status(path: Path) -> dict[str, Any] | None:
    """The last run's validation report, when it uses the current format."""
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    return stored.get("report") if stored.get("version") == STORE_VERSION else None


class ReaderInterest(Interest):
    """One feedback snapshot per run. Only its validation report is persisted."""

    def __init__(self, path: Path | None = None):
        self._path = path
        self._ctx = None
        self._model = None
        self._report = {}

    @property
    def path(self) -> Path:
        return user_paths().interest_model if self._path is None else self._path

    def update(self, ctx: RunContext) -> dict[str, Any]:
        self._ctx = ctx
        self._model = InterestModel.from_context(ctx)
        self._report = self._model.report(ctx)
        _save_report(self._report, self.path)
        return self._report

    def scores(self, ctx: RunContext, topic_id: str | None, paper_ids: Sequence[int]) -> dict[int, InterestScore]:
        model = self._model if self._ctx is ctx else InterestModel.from_context(ctx)
        return model.scores(paper_ids, topic_id)

    def values(self, ctx: RunContext, topic_id: str | None, paper_ids: Sequence[int]) -> dict[int, float]:
        return {paper_id: score.value for paper_id, score in self.scores(ctx, topic_id, paper_ids).items()}

    def ranked_topics(self, ctx: RunContext) -> frozenset[str]:
        if self._ctx is not ctx:
            return frozenset()
        return frozenset(topic for topic, entry in self._report.get("by_topic", {}).items() if entry["ranked"])

    def explore_auc(self, ctx: RunContext) -> float | None:
        return self._report["explore_cv_auc"] if self._ctx is ctx and self._report["explore_validated"] else None
