"""Interest: how likely this reader is to engage with a paper, learned from the cards they read.

One logistic regression per reader, on a low-dimensional projection of the unit pool vectors (the title and
abstract embedding), so it scores any paper with a vector before anyone reads it. It learns from the reader's
Interest-path cards, from both outcomes:

- positive: rated 4-5 for Interest, or deep-marked without an Interest rating;
- weak negative: marked read with neither;
- negative: rated 1-2 for Interest.

An explicit Interest rating wins over a deep mark, as everywhere else in PaperGlean, so a deep-marked card
rated 3 is no example, and neither is a card nobody read. The model never decides which papers belong to a
topic; it does not read seeds or the membership model. The Interest loop compares its values inside one slot only,
so the report's `cv_auc_within_topic` is the figure that matters, and it decides whether the loop uses Interest
tiers at all (`select.min_interest_auc`).

With fewer than `interest.min_examples` engaged or not-engaged examples, the model is neutral: every paper
gets `NEUTRAL`, so Interest changes nothing. The module returns probabilities; the Interest loop ranks by them.
"""

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from paperglean.attributes.base import Interest, RunContext
from paperglean.interest_settings import InterestSettings
from paperglean.paths import user_paths
from paperglean.store.encoding import utc_now

if TYPE_CHECKING:
    from paperglean.config import Settings
    from paperglean.store.db import Database

logger = logging.getLogger(__name__)

NEUTRAL = 0.5
# Principal components of the pool the model is fitted on, and its inverse regularisation strength.
COMPONENTS = 16
C = 1.0
# The projection is fitted on at most this many pool vectors, drawn with a fixed seed.
PROJECTION_SAMPLE = 20_000
CV_FOLDS = 5
CV_REPEATS = 5
STORE_VERSION = 1


class Outcome(StrEnum):
    POSITIVE = "positive"
    WEAK_NEGATIVE = "weak_negative"
    NEGATIVE = "negative"


@dataclass(frozen=True)
class Example:
    paper_id: int
    topic: str | None  # the topic whose slot showed the card
    outcome: Outcome
    weight: float

    @property
    def label(self) -> int:
        return int(self.outcome == Outcome.POSITIVE)


def card_outcome(*, read: bool, interest: int | None, deep_marked: bool) -> Outcome | None:
    """What a card's feedback says about the reader's interest; None when it says nothing."""
    if interest is not None:
        if interest >= 4:
            return Outcome.POSITIVE
        return Outcome.NEGATIVE if interest <= 2 else None
    if deep_marked:
        return Outcome.POSITIVE
    return Outcome.WEAK_NEGATIVE if read else None


def examples(cards: list[dict[str, Any]], settings: InterestSettings) -> list[Example]:
    """The training examples among `cards` (rows of `Database.interest_cards`), in their order."""
    weights = {
        Outcome.POSITIVE: settings.positive,
        Outcome.WEAK_NEGATIVE: settings.weak_negative,
        Outcome.NEGATIVE: settings.negative,
    }
    found = []
    for card in cards:
        outcome = card_outcome(read=card["read"], interest=card["interest"], deep_marked=card["deep_marked"])
        if outcome is not None:
            found.append(Example(card["paper_id"], card["topic"], outcome, weights[outcome]))
    return found


def _unit(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)


@dataclass(frozen=True)
class InterestModel:
    """A trained (or neutral) Interest model and the report on its training.

    `coefficients` and `intercept` act on unit vectors in the embedding space: the projection is folded in. `coefficients` is None for the neutral model.
    """

    embedding_model: str
    dimensions: int
    coefficients: np.ndarray | None
    intercept: float
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def neutral(self) -> bool:
        return self.coefficients is None

    def probabilities(self, vectors: np.ndarray) -> np.ndarray:
        """The probability of engagement for each row of `vectors` (normalised here)."""
        vectors = np.atleast_2d(vectors)
        if self.neutral:
            return np.full(len(vectors), NEUTRAL)
        return expit(_unit(vectors) @ self.coefficients + self.intercept)

    def scores(self, db: "Database", paper_ids: Sequence[int]) -> dict[int, float]:
        """The probability for each paper; `NEUTRAL` for a paper without a vector in the model's space."""
        ids = list(dict.fromkeys(paper_ids))
        vectors = db.embedding_vectors_for(ids, self.embedding_model, self.dimensions)
        found = [paper_id for paper_id in ids if paper_id in vectors]
        values = (
            self.probabilities(np.stack([vectors[paper_id] for paper_id in found])) if found else np.empty(0)
        )
        scored = dict(zip(found, map(float, values)))
        return {paper_id: scored.get(paper_id, NEUTRAL) for paper_id in ids}


def _projection(pool: dict[int, np.ndarray], components: int) -> PCA | None:
    ids = sorted(pool)
    if len(ids) > PROJECTION_SAMPLE:
        ids = sorted(Random(0).sample(ids, PROJECTION_SAMPLE))
    if not ids:
        return None
    matrix = _unit(np.stack([pool[paper_id] for paper_id in ids]))
    count = min(components, len(ids) - 1, matrix.shape[1])
    if count < 1:
        return None
    return PCA(count, svd_solver="full").fit(matrix)


def _fit(features: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, float]:
    """The weighted logistic regression's coefficients and intercept on the projected features."""
    model = LogisticRegression(C=C, max_iter=5000)
    model.fit(features, labels, sample_weight=weights)
    return model.coef_[0], float(model.intercept_[0])


def _cv_auc(
    features: np.ndarray, topics: list[str | None], labels: np.ndarray, weights: np.ndarray,
) -> dict[str, float | None]:
    """Cross-validated AUC over all examples, and over pairs of examples from one topic only.

    `CV_FOLDS`-fold cross-validation, repeated with `CV_REPEATS` fixed shuffles. `all` is the mean AUC of the
    pooled held-out predictions. `within_topic` counts only the pairs one model scored (same fold) in one topic,
    as the Interest loop compares papers: pooling scores of different folds would let each fold's intercept decide pairs.
    """
    folds = min(CV_FOLDS, int(labels.sum()), int(len(labels) - labels.sum()))
    if folds < 2:
        return {"all": None, "within_topic": None}
    topic_array = np.array([topic or "" for topic in topics])
    overall, concordant, pairs = [], 0.0, 0
    for repeat in range(CV_REPEATS):
        predictions = np.zeros(len(labels))
        for train, test in StratifiedKFold(folds, shuffle=True, random_state=repeat).split(features, labels):
            coefficients, intercept = _fit(features[train], labels[train], weights[train])
            predictions[test] = features[test] @ coefficients + intercept
            for topic in np.unique(topic_array[test]):
                rows = test[topic_array[test] == topic]
                positive = predictions[rows[labels[rows] == 1]]
                negative = predictions[rows[labels[rows] == 0]]
                concordant += (positive[:, None] > negative).sum() + 0.5 * (positive[:, None] == negative).sum()
                pairs += len(positive) * len(negative)
        overall.append(roc_auc_score(labels, predictions))
    return {"all": float(np.mean(overall)), "within_topic": float(concordant / pairs) if pairs else None}


def train_interest(db: "Database", settings: "Settings", *, trained_at: str | None = None) -> InterestModel:
    """Train the reader's Interest model from their Interest-path cards; neutral when they are too few."""
    space, dimensions = settings.embedding.space, settings.embedding.dimensions
    config = settings.interest
    found = examples(db.interest_cards(), config)
    pool = db.embedding_vectors(space, dimensions)
    usable = [example for example in found if example.paper_id in pool]
    counts = {outcome.value: sum(example.outcome == outcome for example in usable) for outcome in Outcome}
    engaged = counts[Outcome.POSITIVE]
    not_engaged = counts[Outcome.WEAK_NEGATIVE] + counts[Outcome.NEGATIVE]
    report: dict[str, Any] = {
        "trained_at": trained_at or utc_now(),
        "state": "neutral",
        "examples": {**counts, "without_vector": len(found) - len(usable)},
        "topics": len({example.topic for example in usable}),
        "min_examples": config.min_examples,
        "weights": {outcome.value: getattr(config, outcome.value) for outcome in Outcome},
        "cv_auc": None,
        "cv_auc_within_topic": None,
    }
    neutral = InterestModel(space, dimensions, None, 0.0, report)
    if min(engaged, not_engaged) < config.min_examples:
        report["reason"] = (
            f"needs {config.min_examples} engaged and {config.min_examples} not-engaged cards "
            f"(has {engaged} and {not_engaged})"
        )
        return neutral
    projection = _projection(pool, COMPONENTS)
    if projection is None:
        report["reason"] = "the pool has too few vectors to project"
        return neutral
    features = projection.transform(_unit(np.stack([pool[example.paper_id] for example in usable])))
    topics = [example.topic for example in usable]
    labels = np.array([example.label for example in usable])
    weights = np.array([example.weight for example in usable])
    coefficients, intercept = _fit(features, labels, weights)
    cv = _cv_auc(features, topics, labels, weights)
    # Fold the projection into the model so it acts on unit vectors directly.
    full = projection.components_.T @ coefficients
    report.update(
        state="trained", reason=None, components=int(projection.n_components_),
        cv_auc=cv["all"], cv_auc_within_topic=cv["within_topic"],
    )
    return InterestModel(space, dimensions, full, intercept - float(projection.mean_ @ full), report)


def save_model(model: InterestModel, path: Path) -> None:
    """Replace the stored model atomically."""
    content = json.dumps({
        "version": STORE_VERSION,
        "embedding_model": model.embedding_model,
        "dimensions": model.dimensions,
        "coefficients": None if model.neutral else model.coefficients.tolist(),
        "intercept": model.intercept,
        "report": model.report,
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            tmp.write(content)
            tmp.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def load_model(path: Path, settings: "Settings | None" = None) -> InterestModel | None:
    """The stored model; None when there is none, or when it was trained in another embedding space."""
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    model = InterestModel(
        stored["embedding_model"], stored["dimensions"],
        None if stored["coefficients"] is None else np.array(stored["coefficients"], dtype=np.float64),
        float(stored["intercept"]), stored["report"],
    )
    if settings is not None and (model.embedding_model, model.dimensions) != (
        settings.embedding.space, settings.embedding.dimensions,
    ):
        logger.info("The stored Interest model was trained in another embedding space; ignoring it.")
        return None
    return model


def interest_status(path: Path) -> dict[str, Any] | None:
    """The stored model's report, for `paperglean status`; None before the first training."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))["report"]
    except FileNotFoundError:
        return None


class ReaderInterest(Interest):
    """The Interest attribute: this reader's model, trained in each daily run and stored at `path`.

    `path` defaults to the selected user's `data/interest.json`. Outside a daily run, `values` reads the stored
    model; before the first training every paper gets `NEUTRAL`.
    """

    def __init__(self, path: Path | None = None):
        self._path = path
        self._model: InterestModel | None = None

    @property
    def path(self) -> Path:
        return user_paths().interest_model if self._path is None else self._path

    def update(self, ctx: RunContext) -> dict[str, Any]:
        """Train and store the model; the run's statistics get its report without `trained_at` (the run has its
        own times, and statistics stay the same for the same data)."""
        self._model = train_interest(ctx.db, ctx.settings)
        save_model(self._model, self.path)
        return {key: value for key, value in self._model.report.items() if key != "trained_at"}

    def _current(self, ctx: RunContext) -> InterestModel | None:
        if self._model is None:
            self._model = load_model(self.path, ctx.settings)
        return self._model

    def values(self, ctx: RunContext, topic_id: str, paper_ids: Sequence[int]) -> dict[int, float]:
        """Each paper's probability; `NEUTRAL` for a paper without a vector or before the first training.

        `topic_id` is not used: one model serves every topic, and it says nothing about membership.
        """
        model = self._current(ctx)
        if model is None:
            return dict.fromkeys(paper_ids, NEUTRAL)
        return model.scores(ctx.db, paper_ids)

    def within_topic_auc(self, ctx: RunContext) -> float | None:
        """The trained model's `cv_auc_within_topic`; None for a neutral model or before the first training."""
        model = self._current(ctx)
        if model is None or model.neutral:
            return None
        return model.report.get("cv_auc_within_topic")
