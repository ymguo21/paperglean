"""PubMed Central full text: the PMC ID of a paper, and its JATS XML and PDF.

The PMC ID comes from the record, else from its DOI or PMID through NCBI's ID converter. The XML is
read from the public copy of the PMC Open Access subset on AWS (`pmc-oa-opendata`, no key needed): a
listing of `PMC<n>.` finds the newest version folder `PMC<n>.<v>/`, which holds `PMC<n>.<v>.xml`, the
PDF and figure images. Articles missing there are tried through E-utilities (`efetch`, `db=pmc`), which
returns the same XML for open articles and front matter only for others.
"""

import re
from dataclasses import dataclass
from xml.etree import ElementTree

import httpx

from .download import ExtractionError, TransientPDFError
from .errors import retryable_status
from .pubmed import EUTILS, KEY, TOOL

__all__ = ["KEY", "Article", "convert", "find_pmcid", "normalize_pmcid", "open_copy", "xml"]

IDCONV = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
OPEN_DATA = "https://pmc-oa-opendata.s3.amazonaws.com"
_PMCID = re.compile(r"(?:PMC)?([0-9]+)", re.I)
_FOLDER = re.compile(r"PMC([0-9]+)\.([0-9]+)/")
_S3 = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def normalize_pmcid(value: str | None) -> str | None:
    """`PMC` and digits, or None for anything else."""
    match = _PMCID.fullmatch((value or "").strip())
    return f"PMC{match[1]}" if match else None


@dataclass(frozen=True)
class Article:
    """Where one PMC article's files are: the XML and, when the open copy has one, the PDF."""

    pmcid: str
    xml_url: str | None
    pdf_url: str | None


def _get(client: httpx.Client, url: str, **kwargs) -> httpx.Response:
    try:
        response = client.get(url, **kwargs)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        error = TransientPDFError if retryable_status(status) else ExtractionError
        raise error(f"HTTP {status}", status=status) from None
    except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
        raise TransientPDFError(type(exc).__name__) from None
    except httpx.HTTPError as exc:
        raise ExtractionError(type(exc).__name__) from None
    return response


def convert(client: httpx.Client, identifier: str, key: str | None = None) -> dict:
    """The ID converter's record for one DOI, PMID or PMC ID (keys `pmcid`, `pmid`, `doi`), or {} when PMC lacks it."""
    params = {"ids": identifier, "format": "json", "tool": TOOL, **({"api_key": key} if key else {})}
    response = _get(client, IDCONV, params=params)
    try:
        records = response.json().get("records") or []
    except ValueError:
        raise TransientPDFError("PMC ID converter: invalid response") from None
    record = records[0] if records else {}
    if record.get("status") == "error" or not record.get("pmcid"):
        return {}
    return {name: str(record[name]) for name in ("pmcid", "pmid", "doi") if record.get(name)}


def find_pmcid(client: httpx.Client, *, pmcid: str | None, doi: str | None, pmid: str | None,
               key: str | None = None) -> str | None:
    """The record's PMC ID, else the one PMC lists for its DOI or PMID; None when PMC has neither."""
    if found := normalize_pmcid(pmcid):
        return found
    for identifier in (doi, pmid):
        if identifier and (record := convert(client, identifier, key)):
            return normalize_pmcid(record["pmcid"])
    return None


def open_copy(client: httpx.Client, pmcid: str) -> Article | None:
    """The newest version of the article in the open-data copy on AWS, or None when it is not there."""
    response = _get(client, f"{OPEN_DATA}/", params={"list-type": "2", "prefix": f"{pmcid}."})
    try:
        root = ElementTree.fromstring(response.content)
    except ElementTree.ParseError:
        raise TransientPDFError("PMC open data: invalid listing") from None
    keys = [node.text or "" for node in root.iter(f"{_S3}Key")]
    versions = sorted({int(match[2]) for key in keys if (match := _FOLDER.match(key)) and f"PMC{match[1]}" == pmcid})
    if not versions:
        return None
    folder = f"{pmcid}.{versions[-1]}"
    found = set(keys)
    xml, pdf = f"{folder}/{folder}.xml", f"{folder}/{folder}.pdf"
    return Article(
        pmcid, f"{OPEN_DATA}/{xml}" if xml in found else None, f"{OPEN_DATA}/{pdf}" if pdf in found else None,
    )


def xml(client: httpx.Client, article: Article | None, pmcid: str, key: str | None = None) -> bytes:
    """The article's JATS XML: from the open copy when it has one, else from E-utilities."""
    if article is not None and article.xml_url:
        return _get(client, article.xml_url).content
    params = {"db": "pmc", "id": pmcid.removeprefix("PMC"), "tool": TOOL, **({"api_key": key} if key else {})}
    return _get(client, f"{EUTILS}/efetch.fcgi", params=params).content
