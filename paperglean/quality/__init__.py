"""Quality: a paper's value as work, a number from 1 to 5 (docs/development/attributes.md).

- `compose` turns one screening's sub-scores into the composed Quality (`paperglean.quality.compose`);
- `update_calibration` refits the correction from the reader's quality scores, once per daily run and separately
  for each contribution profile (`paperglean.quality.calibrate`), and stores it;
- `paper_qualities` gives each screened paper its Quality: the composed value through the stored calibration;
- `record_deep_read_score` stores the score a deep read ended with, which weighs more in the calibration.

`ScreenedQuality` is the Quality attribute of a daily run (`paperglean.attributes.load_attributes`).
"""

import json
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from paperglean.attributes.base import Quality, RunContext
from paperglean.quality.calibrate import NO_CALIBRATION, Calibration, Calibrations, Observation, fit_profiles
from paperglean.quality.compose import Composition, compose
from paperglean.quality.settings import DEFAULT_QUALITY, QualitySettings
from paperglean.store.encoding import utc_now

if TYPE_CHECKING:
    from paperglean.store.db import Database

DEEP_READ_SOURCES = ("agent", "reader")

__all__ = [
    "Calibration", "Calibrations", "Composition", "QualitySettings", "ScreenedQuality", "compose", "load_calibration",
    "paper_qualities", "quality_settings", "record_deep_read_score", "update_calibration",
]


def quality_settings(settings: Any) -> QualitySettings:
    """The `quality` settings section, or the defaults for settings built without it."""
    return getattr(settings, "quality", None) or DEFAULT_QUALITY


def load_calibration(db: "Database") -> Calibrations:
    """The calibrations the last daily run stored, or none before the first fit."""
    stored = db.quality_calibration()
    return Calibrations.from_json(stored[1]) if stored else NO_CALIBRATION


def observations(db: "Database", settings: QualitySettings) -> list[Observation]:
    """One observation per scored paper: its deep-read score when it has one, otherwise its card's Quality rating.

    A deep-read score comes from reading the whole paper, so it replaces the card's rating of the same paper and
    counts `calibration.deep_read_weight` times as much. Papers whose stored output cannot be composed are skipped.
    """
    found = []
    for row in db.quality_scored_papers():
        output = json.loads(row["output_json"])
        composed, profile = compose(output, settings).value, output["profile"]
        if row["deep_score"] is not None:
            found.append(Observation(
                composed=composed, score=float(row["deep_score"]), weight=settings.calibration.deep_read_weight,
                source="deep_read", profile=profile,
            ))
        else:
            found.append(Observation(
                composed=composed, score=float(row["card_quality"]), weight=1.0, source="card", profile=profile,
            ))
    return found


def update_calibration(db: "Database", settings: QualitySettings) -> dict[str, Any]:
    """Refit the calibration from every quality score the reader has given, store it, and return it as stored."""
    calibration = fit_profiles(observations(db, settings), settings.calibration.prior_weight)
    model = calibration.to_json()
    with db.transaction():
        db.set_quality_calibration(model, now=utc_now())
    return model


def paper_qualities(
    db: "Database", settings: QualitySettings, paper_ids: Iterable[int], calibration: Calibrations | None = None,
) -> dict[int, float]:
    """Each screened paper's Quality, 1 to 5: its composed value through its contribution profile's calibration.

    Papers without a Screening are left out.
    """
    calibration = load_calibration(db) if calibration is None else calibration
    return {
        paper_id: calibration.apply(output["profile"], compose(output, settings).value)
        for paper_id, output in db.screening_outputs(paper_ids).items()
    }


def record_deep_read_score(
    db: "Database", ref: str, score: int, *, source: str = "agent", reason: str | None = None,
) -> dict[str, Any]:
    """Store the quality score a deep read of the card `ref` ended with.

    A later score replaces the earlier one, except that the agent never replaces a score the reader gave: the
    reader's correction stands until the reader changes it.
    """
    if type(score) is not int or not 1 <= score <= 5:
        raise ValueError("score must be an integer from 1 to 5")
    if source not in DEEP_READ_SOURCES:
        raise ValueError(f"source must be one of {', '.join(DEEP_READ_SOURCES)}")
    reason = " ".join(reason.split()) if reason else None
    with db.transaction(immediate=True):
        paper_id = db.card_paper_id(ref)
        previous = db.deep_read_score(paper_id)
        kept = previous is not None and previous["source"] == "reader" and source == "agent"
        if not kept:
            db.set_deep_read_score(paper_id, score=score, source=source, reason=reason, now=utc_now())
        current = db.deep_read_score(paper_id)
    return {"ref": ref, "paper_id": paper_id, **current, "previous": previous, "replaced": not kept}


class ScreenedQuality(Quality):
    """Quality composed from the screening's sub-scores and calibrated to the reader's quality scores."""

    def update(self, ctx: RunContext) -> dict[str, Any]:
        return update_calibration(ctx.db, quality_settings(ctx.settings))

    def values(self, ctx: RunContext, topic_id: str, paper_ids: Sequence[int]) -> dict[int, float]:
        return paper_qualities(ctx.db, quality_settings(ctx.settings), paper_ids)
