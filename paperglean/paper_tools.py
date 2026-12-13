"""Connect the paper tools to PaperGlean: user settings and card references.

paperglean/__init__.py registers PaperGlean as the paper tools' host.
"""

from paperglean.config import Settings, load_settings
from paperglean.papers.refs import Ref
from paperglean.papers.service import PaperService
from paperglean.paths import paperglean_home, selected_user_id, user_ids, user_paths


def settings_for(user: str | None, refs: list[Ref]) -> Settings:
    """Use a user's settings when one is selected or a card ref needs a pool; otherwise shared settings."""
    if user is not None or selected_user_id() is not None or any(ref.kind == "card" for ref in refs):
        return load_settings(paths=user_paths(user))
    if len(user_ids(paperglean_home())) == 1:
        return load_settings(paths=user_paths())
    return load_settings(shared_only=True)


def paper_service(user: str | None) -> PaperService:
    return PaperService(lambda refs: settings_for(user, refs), user=user)


def card_lookup(ref: Ref, user: str | None) -> tuple[Ref, dict, str | None]:
    """Return a card's lookup ref, its stored IDs, and the PDF URL its listing gave."""
    from paperglean.feedback import CardNotFound
    from paperglean.store.db import Database

    path = user_paths(user).db
    if not path.is_file():
        raise CardNotFound(f"No card matches {ref.value}")
    with Database.read_only(path) as db:
        paper_id = db.card_paper_id(ref.value)
        paper = db.paper_links(paper_id)
        more = db.paper_source_ids(paper_id) if paper is not None else {}
    if paper is None:
        raise CardNotFound(f"No card matches {ref.value}")
    ids = {kind: value for kind, value in (
        ("arxiv", paper.arxiv_id), ("doi", paper.doi), ("openreview", paper.openreview_id),
        ("pmid", more.get("pmid")),
    ) if value}
    kind, value = next(iter(ids.items()), ("title", paper.title))
    ids.update({name: more[name] for name in ("pmcid", "preprint_doi") if name in more})
    return Ref(kind, value), ids, paper.pdf_url
