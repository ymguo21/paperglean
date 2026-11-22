"""Record partial feedback on published cards."""

import re
import sqlite3
from datetime import date

from paperflow.store.db import Database, utc_now


class CardNotFound(ValueError):
    """No published card matches the reference."""


UNREAD_FILTER = "COALESCE(f.read, 0) = 0"


def feedback_fields(row: sqlite3.Row | dict) -> dict:
    return {
        "interest": row["interest"],
        "quality": row["quality"],
        "note": row["note"],
        "read": bool(row["read"]),
    }


def write_feedback(
    db: Database, ref: str, *, interest: int | None = None, quality: int | None = None,
    note: str | None = None, read: bool | None = None,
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
    if read is not None:
        if type(read) is not bool:
            raise ValueError("read must be a boolean")
        updates["read"] = int(read)
    if not updates:
        raise ValueError("Provide at least one feedback field")
    if re.fullmatch(r"[0-9]+", ref):
        condition, params = "paper_id = ?", (int(ref),)
    elif match := re.fullmatch(r"(\d{4}-\d{2}-\d{2})/([1-9][0-9]*)", ref):
        condition, params = "run_date = ? AND card_no = ?", (date.fromisoformat(match[1]).isoformat(), int(match[2]))
    else:
        raise ValueError("Pass a paper id or a card reference in YYYY-MM-DD/number format")
    if params[-1] > 2**63 - 1:
        raise CardNotFound(f"No card matches {ref}")
    with db.transaction(immediate=True) as conn:
        row = conn.execute(
            f"SELECT paper_id FROM screenings WHERE card_no IS NOT NULL AND {condition}", params
        ).fetchone()
        if row is None:
            raise CardNotFound(f"No card matches {ref}")
        # updated_at is the rating time, so marking a card read leaves an existing value alone.
        rated = updates.keys() != {"read"}
        updates["updated_at"] = utc_now()
        fields = ", ".join(updates)
        placeholders = ", ".join("?" for _ in updates)
        replacements = ", ".join(
            f"{key} = excluded.{key}" for key in updates if rated or key != "updated_at"
        )
        feedback = conn.execute(
            f"""
            INSERT INTO feedback (paper_id, {fields}) VALUES (?, {placeholders})
            ON CONFLICT (paper_id) DO UPDATE SET {replacements}
            RETURNING interest, quality, note, read
            """,
            (row["paper_id"], *updates.values()),
        ).fetchone()
    return feedback_fields(feedback)
