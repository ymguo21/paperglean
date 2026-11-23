"""Parse paper references and resolve card identifiers without updating the pool."""

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from urllib.parse import parse_qs, unquote, urlsplit

from paperglean.papers.rate import ARXIV_HOSTS
from paperglean.paths import user_paths

_ARXIV_ID = re.compile(r"(?:[0-9]{4}\.[0-9]{4,5}|[A-Za-z.-]+/[0-9]{7})(?:v[0-9]+)?")
_ARXIV_VERSION = re.compile(r"v[0-9]+$")
_CARD = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2})/[1-9][0-9]*")
_DOI = re.compile(r"10\.[0-9]+/\S+")
_ID = re.compile(r"[A-Za-z0-9_-]+")
_PMID = re.compile(r"[0-9]+")

ACCEPTED_REFS = (
    'arxiv:<id>, doi:<doi>, openreview:<forum id>, pmid:<id>, s2:<paper id>, '
    'title:"Exact Title", a paper URL from arXiv, DOI, OpenReview, PubMed or '
    'Semantic Scholar, or a card reference YYYY-MM-DD/N'
)


@dataclass(frozen=True)
class Ref:
    kind: str
    value: str


def is_arxiv_id(value: str) -> bool:
    return _ARXIV_ID.fullmatch(value) is not None


def unversioned(value: str) -> str:
    return _ARXIV_VERSION.sub("", value)


def arxiv_id(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip()
    if value.lower().startswith("arxiv:"):
        value = value[6:]
    if value.startswith(("https://", "http://")):
        kind, identifier = _url_ref(value)
        return identifier if kind == "arxiv" and is_arxiv_id(identifier) else None
    return value if is_arxiv_id(value) else None


def _url_ref(value: str) -> tuple[str, str]:
    parsed = urlsplit(value)
    host = parsed.hostname
    path = unquote(parsed.path.strip("/"))
    prefix, _, rest = path.partition("/")
    if host in ARXIV_HOSTS and prefix in {"abs", "html", "pdf"}:
        return "arxiv", rest.removesuffix(".pdf")
    if host in {"doi.org", "dx.doi.org", "www.doi.org"}:
        return "doi", path
    if host in {"openreview.net", "www.openreview.net"} and prefix in {"forum", "pdf"}:
        return "openreview", parse_qs(parsed.query).get("id", [rest.removesuffix(".pdf")])[0]
    if host == "pubmed.ncbi.nlm.nih.gov":
        return "pmid", path
    if host in {"semanticscholar.org", "www.semanticscholar.org"} and prefix in {"paper", "reader"}:
        return "s2", rest.rsplit("/", 1)[-1]
    return "", ""


def parse_ref(ref: str) -> Ref:
    ref = ref.strip()
    if card := _CARD.fullmatch(ref):
        try:
            date.fromisoformat(card[1])
        except ValueError:
            pass
        else:
            return Ref("card", ref)
    try:
        if ref.startswith(("https://", "http://")):
            kind, value = _url_ref(ref)
        else:
            kind, _, value = ref.partition(":")
            kind, value = kind.lower(), value.strip()
    except ValueError:
        kind, value = "", ""
    if kind == "title":
        if value.startswith('"') and value.endswith('"'):
            value = value[1:-1].strip()
        if value:
            return Ref(kind, value)
    patterns = {"arxiv": _ARXIV_ID, "doi": _DOI, "openreview": _ID, "pmid": _PMID, "s2": _ID}
    if kind in patterns and patterns[kind].fullmatch(value):
        return Ref(kind, value)
    raise ValueError(f"Invalid paper reference {ref!r}. Accepted forms: {ACCEPTED_REFS}")


def card_refs(ref: Ref, user: str | None) -> tuple[Ref, dict, str | None]:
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
