"""Connect the paper tools to PaperGlean: user settings and card references.

paperglean/__init__.py registers PaperGlean as the paper tools' host.
"""

import os
import sqlite3
from contextlib import closing

from paperglean.config import Settings, load_settings
from paperglean.papers.refs import Ref
from paperglean.papers.service import PaperService
from paperglean.paths import paperglean_home, user_ids, user_paths


def settings_for(user: str | None, refs: list[Ref]) -> Settings:
    """Use a user's settings when one is selected or a card ref needs a pool; otherwise shared settings."""
    if user is not None or os.environ.get("PAPERGLEAN_USER") is not None or any(ref.kind == "card" for ref in refs):
        return load_settings(paths=user_paths(user))
    if len(user_ids(paperglean_home())) == 1:
        return load_settings(paths=user_paths())
    return load_settings(shared_only=True)


def paper_service(user: str | None) -> PaperService:
    return PaperService(lambda refs: settings_for(user, refs), user=user)


def card_lookup(ref: Ref, user: str | None) -> tuple[Ref, dict, str | None]:
    """Return a card's lookup ref, its stored IDs, and the PDF URL its listing gave."""
    from paperglean.feedback import CardNotFound, _card_paper_id

    path = user_paths(user).db
    if not path.is_file():
        raise CardNotFound(f"No card matches {ref.value}")
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        paper_id = _card_paper_id(conn, ref.value)
        row = conn.execute(
            "SELECT arxiv_id, doi, openreview_id, title, pdf_url FROM papers WHERE id = ?", (paper_id,)
        ).fetchone()
    if row is None:
        raise CardNotFound(f"No card matches {ref.value}")
    ids = {kind: row[column] for kind, column in (
        ("arxiv", "arxiv_id"), ("doi", "doi"), ("openreview", "openreview_id"),
    ) if row[column]}
    kind, value = next(iter(ids.items()), ("title", row["title"]))
    return Ref(kind, value), ids, row["pdf_url"]
