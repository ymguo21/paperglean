"""Record partial feedback on published cards."""

from paperglean.store.db import Database, utc_now
from paperglean.store.feedback import CardNotFound  # noqa: F401  (re-exported for callers)
from paperglean.store.records import Feedback


def feedback_fields(feedback: Feedback) -> dict:
    return {
        "interest": feedback.interest,
        "quality": feedback.quality,
        "note": feedback.note,
        "read": feedback.read,
        "read_at": feedback.read_at,
        "deep_marked_at": feedback.deep_marked_at,
        "deep_done_at": feedback.deep_done_at,
        "seen_enough": feedback.seen_enough,
    }


def write_feedback(
    db: Database, ref: str, *, interest: int | None = None, quality: int | None = None,
    note: str | None = None, read: bool | None = None, deep: bool | None = None,
    deep_done: bool | None = None, seen_enough: str | None = None,
) -> dict:
    """Write the given feedback on a published card and return its whole feedback.

    `seen_enough` is "insight" (later papers that repeat or extend the card's insight are withheld), "facet" (the
    card's facet rests for `insights.rest_days`), or "" to clear it. It is never a negative example for the gate:
    the paper still belongs to its topic.
    """
    updates = {}
    for key, score in (("interest", interest), ("quality", quality)):
        if score is None:
            continue
        if type(score) is not int or not 0 <= score <= 5:
            raise ValueError(f"{key} must be an integer from 1 to 5 (0 clears it)")
        updates[key] = score or None
    if note is not None:
        if not isinstance(note, str):
            raise ValueError("note must be a string")
        note.encode("utf-8")
        updates["note"] = note or None
    rated = bool(updates)
    if seen_enough is not None:
        if seen_enough not in ("insight", "facet", ""):
            raise ValueError("seen_enough must be insight, facet or empty")
        updates["seen_enough"] = seen_enough or None
    if read is not None:
        if type(read) is not bool:
            raise ValueError("read must be a boolean")
        updates["read"] = int(read)
    if deep is not None and type(deep) is not bool:
        raise ValueError("deep must be a boolean")
    if deep_done is not None and type(deep_done) is not bool:
        raise ValueError("deep_done must be a boolean")
    if deep is False and deep_done is True:
        raise ValueError("Cannot mark deep_done while clearing deep")
    if not updates and deep is None and deep_done is None and seen_enough is None:
        raise ValueError("Provide at least one feedback field")
    with db.transaction(immediate=True):
        paper_id = db.card_paper_id(ref)
        now = utc_now()
        if read is not None:
            updates["read_at"] = now if read else None
        if seen_enough is not None:
            updates["seen_enough_at"] = now if seen_enough else None
        if deep is not None:
            updates["deep_marked_at"] = now if deep else None
            if not deep:
                updates["deep_done_at"] = None
        if deep_done is True:
            updates.setdefault("deep_marked_at", now)
            updates["deep_done_at"] = now
        elif deep_done is False:
            updates["deep_done_at"] = None
        # First marks keep their original time when set again.
        keep_first = set()
        if read is True:
            keep_first.add("read_at")
        if deep is True or deep_done is True:
            keep_first.add("deep_marked_at")
        if deep_done is True:
            keep_first.add("deep_done_at")
        feedback = db.upsert_feedback(paper_id, updates, now=now, keep_first=keep_first, touch=rated)
    return feedback_fields(feedback)


def mark_deep_done(db: Database, ref: str) -> dict:
    with db.transaction(immediate=True):
        paper_id = db.card_paper_id(ref)
        feedback = db.set_deep_done(paper_id, utc_now())
        if feedback is None:
            raise ValueError(f"Card {ref} is not marked for deep reading")
    return feedback_fields(feedback)
