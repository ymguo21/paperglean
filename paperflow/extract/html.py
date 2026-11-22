"""Retrieve and extract paper sections from arXiv HTML."""

import re
from urllib.parse import urlsplit

import httpx
from lxml import etree

from paperflow.sources.arxiv_rate import ARXIV_HOSTS
from paperflow.store.db import normalize_title


_ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z][a-z.\-]+/\d{7})(?:v\d+)?", re.I)
_ATOM = "{http://www.w3.org/2005/Atom}"


def arxiv_id(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip().removeprefix("arXiv:").removeprefix("arxiv:")
    if value.startswith(("https://", "http://")):
        url = urlsplit(value)
        prefix, _, identifier = url.path.lstrip("/").partition("/")
        if url.hostname not in ARXIV_HOSTS or prefix not in {"abs", "html", "pdf"}:
            return None
        value = identifier.removesuffix(".pdf")
    return value if _ARXIV_ID.fullmatch(value) else None


def lookup_title(client: httpx.Client, title: str, norm_title: str) -> str | None:
    phrase = " ".join(title.split()).replace("\\", "\\\\").replace('"', '\\"')
    response = client.get(
        "https://export.arxiv.org/api/query",
        params={"search_query": f'ti:"{phrase}"', "max_results": 20},
    )
    response.raise_for_status()
    feed = etree.fromstring(response.content, parser=etree.XMLParser(resolve_entities=False))
    for entry in feed.findall(f"{_ATOM}entry"):
        entry_title = entry.findtext(f"{_ATOM}title", "")
        if normalize_title(entry_title) == norm_title:
            identifier = arxiv_id(entry.findtext(f"{_ATOM}id"))
            if identifier:
                return identifier
    return None


def fetch_html(client: httpx.Client, identifier: str) -> bytes:
    response = client.get(f"https://arxiv.org/html/{identifier}")
    response.raise_for_status()
    return response.content
