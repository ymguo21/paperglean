"""Parse paper references and resolve card identifiers without updating the pool."""

import re
from dataclasses import dataclass
from datetime import date
from urllib.parse import parse_qs, unquote, urlsplit

from .rate import ARXIV_HOSTS

_ARXIV_ID = re.compile(r"(?:[0-9]{4}\.[0-9]{4,5}|[A-Za-z.-]+/[0-9]{7})(?:v[0-9]+)?")
_ARXIV_VERSION = re.compile(r"v[0-9]+$")
_CARD = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2})/[1-9][0-9]*")
_DOI = re.compile(r"10\.[0-9]+/\S+")
_ID = re.compile(r"[A-Za-z0-9_-]+")
_OPENALEX_ID = re.compile(r"[Ww][0-9]+")
_PMID = re.compile(r"[1-9][0-9]{0,9}")
_PMCID = re.compile(r"(?:PMC|pmc)?[1-9][0-9]{0,9}")
_PREPRINT_HOSTS = {"www.biorxiv.org", "biorxiv.org", "www.medrxiv.org", "medrxiv.org"}

_REFS = (
    'arxiv:<id>, doi:<doi>, openreview:<forum id>, openalex:<W id>, s2:<paper id>, pmid:<PubMed id>, '
    'pmcid:PMC<n>, title:"Exact Title", a paper URL from arXiv, DOI, OpenReview, OpenAlex, Semantic Scholar, '
    'PubMed, PMC or bioRxiv'
)
ACCEPTED_REFS = f"{_REFS}, or a card reference YYYY-MM-DD/N"


def accepted_refs(*, cards: bool) -> str:
    """The reference forms to tell a reader about; a host without cards leaves card references out."""
    return ACCEPTED_REFS if cards else _REFS.replace(", a paper URL", ", or a paper URL")


@dataclass(frozen=True)
class Ref:
    kind: str
    value: str


def is_arxiv_id(value: str) -> bool:
    return _ARXIV_ID.fullmatch(value) is not None


def is_doi(value: str) -> bool:
    return _DOI.fullmatch(value) is not None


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
    if host in {"openalex.org", "www.openalex.org", "api.openalex.org"}:
        return "openalex", path.removeprefix("works/")
    if host in {"semanticscholar.org", "www.semanticscholar.org"} and prefix in {"paper", "reader"}:
        return "s2", rest.rsplit("/", 1)[-1]
    if host == "pubmed.ncbi.nlm.nih.gov":
        return "pmid", path
    if host == "pmc.ncbi.nlm.nih.gov" and prefix == "articles":
        return "pmcid", rest.split("/", 1)[0]
    if host in {"www.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov"} and path.startswith("pmc/articles/"):
        return "pmcid", path.split("/")[2]
    if host in _PREPRINT_HOSTS and prefix == "content":
        # https://www.biorxiv.org/content/10.1101/2024.12.16.628673v1(.full)
        doi = re.sub(r"v[0-9]+(?:\.full(?:\.pdf|-text)?|\.article-[a-z]+)?$", "", rest)
        return "doi", doi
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
    patterns = {
        "arxiv": _ARXIV_ID, "doi": _DOI, "openreview": _ID, "openalex": _OPENALEX_ID, "s2": _ID, "pmid": _PMID,
        "pmcid": _PMCID,
    }
    if kind in patterns and patterns[kind].fullmatch(value):
        if kind == "pmcid":
            value = f"PMC{value.upper().removeprefix('PMC')}"
        return Ref(kind, value.upper() if kind == "openalex" else value)
    raise ValueError(f"Invalid paper reference {ref!r}. Accepted forms: {ACCEPTED_REFS}")
