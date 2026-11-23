"""Record partial feedback on published cards."""

import re
import sqlite3
from datetime import date

from paperglean.store.db import Database, utc_now


class CardNotFound(ValueError):
    """No published card matches the reference."""


UNREAD_FILTER = "COALESCE(f.read, 0) = 0"
_FEEDBACK_COLUMNS = "interest, quality, note, read, read_at, deep_marked_at, deep_done_at"


def feedback_fields(row: sqlite3.Row | dict) -> dict:
    return {
        "interest": row["interest"],
        "quality": row["quality"],
        "note": row["note"],
        "read": bool(row["read"]),
        "read_at": row["read_at"],
        "deep_marked_at": row["deep_marked_at"],
        "deep_done_at": row["deep_done_at"],
    }


def _card_paper_id(conn: sqlite3.Connection, ref: str) -> int:
    if re.fullmatch(r"[0-9]+", ref):
        condition, params = "paper_id = ?", (int(ref),)
    elif match := re.fullmatch(r"(\d{4}-\d{2}-\d{2})/([1-9][0-9]*)", ref):
        condition, params = "run_date = ? AND card_no = ?", (date.fromisoformat(match[1]).isoformat(), int(match[2]))
    else:
        raise ValueError("Pass a paper id or a card reference in YYYY-MM-DD/number format")
    if params[-1] > 2**63 - 1:
        raise CardNotFound(f"No card matches {ref}")
    row = conn.execute(
        f"SELECT paper_id FROM screenings WHERE card_no IS NOT NULL AND {condition}", params
    ).fetchone()
    if row is None:
        raise CardNotFound(f"No card matches {ref}")
    return row["paper_id"]


def write_feedback(
    db: Database, ref: str, *, interest: int | None = None, quality: int | None = None,
    note: str | None = None, read: bool | None = None, deep: bool | None = None,
    deep_done: bool | None = None,
) -> dict:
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
    if not updates and deep is None and deep_done is None:
        raise ValueError("Provide at least one feedback field")
    with db.transaction(immediate=True) as conn:
        paper_id = _card_paper_id(conn, ref)
        now = utc_now()
        if read is not None:
            updates["read_at"] = now if read else None
        if deep is not None:
            updates["deep_marked_at"] = now if deep else None
            if not deep:
                updates["deep_done_at"] = None
        if deep_done is True:
            updates.setdefault("deep_marked_at", now)
            updates["deep_done_at"] = now
        elif deep_done is False:
            updates["deep_done_at"] = None
        replacements = {
            key: f"excluded.{key}" for key in updates
        }
        if read is True:
            replacements["read_at"] = "COALESCE(feedback.read_at, excluded.read_at)"
        if deep is True or deep_done is True:
            replacements["deep_marked_at"] = "COALESCE(feedback.deep_marked_at, excluded.deep_marked_at)"
        if deep_done is True:
            replacements["deep_done_at"] = "COALESCE(feedback.deep_done_at, excluded.deep_done_at)"
        if rated:
            replacements["updated_at"] = "excluded.updated_at"
        updates["updated_at"] = now
        fields = ", ".join(updates)
        placeholders = ", ".join("?" for _ in updates)
        assignments = ", ".join(f"{key} = {value}" for key, value in replacements.items())
        feedback = conn.execute(
            f"""
            INSERT INTO feedback (paper_id, {fields}) VALUES (?, {placeholders})
            ON CONFLICT (paper_id) DO UPDATE SET {assignments}
            RETURNING {_FEEDBACK_COLUMNS}
            """,
            (paper_id, *updates.values()),
        ).fetchone()
    return feedback_fields(feedback)


def mark_deep_done(db: Database, ref: str) -> dict:
    with db.transaction(immediate=True) as conn:
        paper_id = _card_paper_id(conn, ref)
        feedback = conn.execute(
            f"""
            UPDATE feedback SET deep_done_at = ?
            WHERE paper_id = ? AND deep_marked_at IS NOT NULL
            RETURNING {_FEEDBACK_COLUMNS}
            """,
            (utc_now(), paper_id),
        ).fetchone()
        if feedback is None:
            raise ValueError(f"Card {ref} is not marked for deep reading")
    return feedback_fields(feedback)
