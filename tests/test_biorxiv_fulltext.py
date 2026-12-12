"""The `biorxiv` fetcher against a fake requester-pays bucket laid out as the unverified leads describe."""

import io
import json
import zipfile
from dataclasses import replace
from datetime import date
from pathlib import Path

import httpx
import pytest

from paperglean.models import Bucket, SourceRecord
from paperglean.papers import biorxiv
from paperglean.papers.download import ExtractionError
from paperglean.papers.host import state_dir
from paperglean.testing import MockHTTP, run_fetcher

NATURE = (Path(__file__).parent / "fixtures" / "jats" / "nature-style.xml").read_bytes()
DOI = "10.1101/2026.11.30.000001"
BUCKET = f"https://{biorxiv.HOST}"
KEYS = {"AWS_ACCESS_KEY_ID": "AKIDEXAMPLE", "AWS_SECRET_ACCESS_KEY": "not-a-real-secret"}


def _preprint(doi: str) -> bytes:
    article = NATURE.replace(b'<article-id pub-id-type="doi">10.1038/s00000-026-00001-x</article-id>',
                             f'<article-id pub-id-type="doi">{doi}</article-id>'.encode())
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.xml", "<manifest/>")
        archive.writestr("content/paper.xml", article)
        archive.writestr("content/paper.pdf", b"%PDF-1.4 not parsed here")
    return buffer.getvalue()


ARCHIVES = {  # key -> (archive, last modified)
    "Current_Content/December_2026/aaaa.meca": (_preprint("10.1101/2026.12.01.000002"), "2026-12-03T00:00:00.000Z"),
    "Current_Content/December_2026/bbbb.meca": (_preprint(DOI), "2026-12-02T00:00:00.000Z"),
    "Current_Content/November_2026/cccc.meca": (_preprint("10.1101/2026.11.02.000003"), "2026-11-05T00:00:00.000Z"),
}


def _bucket(request: httpx.Request) -> httpx.Response:
    assert request.url.host == biorxiv.HOST and request.headers["x-amz-request-payer"] == "requester"
    assert request.headers["authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/")
    key = request.url.path.lstrip("/")
    if not key:
        prefix = request.url.params["prefix"]
        contents = "".join(
            f"<Contents><Key>{name}</Key><LastModified>{modified}</LastModified><Size>{len(data)}</Size></Contents>"
            for name, (data, modified) in ARCHIVES.items() if name.startswith(prefix)
        )
        return httpx.Response(200, content=(
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><IsTruncated>false</IsTruncated>'
            f"{contents}</ListBucketResult>").encode())
    data = ARCHIVES[key][0]
    start, end = (int(value) for value in request.headers["range"].removeprefix("bytes=").split("-"))
    return httpx.Response(206, content=data[start:end + 1])


def _record(**changes) -> SourceRecord:
    base = SourceRecord(source="biorxiv", source_id=DOI, bucket=Bucket.FEED, title="A preprint", abstract="",
                        authors=(), paper_date=date(2026, 12, 2), url=f"https://www.biorxiv.org/content/{DOI}v1",
                        doi=DOI, preprint_doi=DOI, venue="bioRxiv")
    return replace(base, **changes)


def test_biorxiv_reads_the_archive_of_the_doi_and_remembers_every_archive_it_opened():
    http = MockHTTP(_bucket)
    run = run_fetcher("biorxiv", _record(), http=http, env=KEYS, route="ai4bio")
    assert run.result.markdown.startswith("# A synthetic sequence model")
    assert (run.result.version, run.result.jats, run.result.source) == ("preprint", True, "biorxiv")
    assert run.result.pdf == b"%PDF-1.4 not parsed here"
    index = json.loads((state_dir() / "biorxiv-index.json").read_text())
    # the November folder (the DOI's month) is listed and its archive opened, then December's closest archive
    assert {entry["doi"] for entry in index.values()} == {"10.1101/2026.11.02.000003", DOI}
    assert index["Current_Content/December_2026/bbbb.meca"]["xml"] == "content/paper.xml"

    again = MockHTTP(_bucket)
    text_only = run_fetcher("biorxiv", _record(), http=again, env=KEYS, route="ai4bio", figures=False)
    assert text_only.result.pdf == b""
    opened = {request.url.path for request in again.requests if request.url.path != "/"}
    assert opened == {"/Current_Content/December_2026/bbbb.meca"}  # found in the index, read once


def test_a_journal_article_is_read_through_the_preprint_it_names():
    journal = _record(source="natmeth", bucket=Bucket.JOURNAL, doi="10.1038/s41592-026-00001-x", venue="Nature Methods")
    assert run_fetcher("biorxiv", journal, http=MockHTTP(_bucket), env=KEYS).result.markdown


def test_biorxiv_fails_at_once_without_a_bioRxiv_doi_or_aws_keys():
    nothing = MockHTTP({})
    with pytest.raises(ExtractionError, match="^no bioRxiv DOI$"):
        run_fetcher("biorxiv", _record(doi="10.1038/x", preprint_doi=None), http=nothing, env=KEYS)
    with pytest.raises(ExtractionError, match="set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY") as failure:
        run_fetcher("biorxiv", _record(), http=nothing, env={"AWS_ACCESS_KEY_ID": "AKIDEXAMPLE"})
    assert "AKIDEXAMPLE" not in str(failure.value)
    assert nothing.requests == []


def test_a_doi_the_bucket_lacks_is_not_found():
    with pytest.raises(ExtractionError, match="not found in bioRxiv's bucket"):
        run_fetcher("biorxiv", _record(doi="10.1101/2026.10.01.000009", preprint_doi="10.1101/2026.10.01.000009"),
                    http=MockHTTP(_bucket), env=KEYS)


def test_dates_and_folders():
    assert biorxiv.posted_on("10.64898/2026.12.08.772281", None) == date(2026, 12, 8)
    assert biorxiv.posted_on("10.1101/123456", date(2020, 1, 2)) == date(2020, 1, 2)
    assert biorxiv.month_folder(date(2026, 12, 8)) == "Current_Content/December_2026/"
    assert biorxiv.preprint_doi(_record(doi="10.1038/x", preprint_doi="10.64898/2026.12.08.772281")) == (
        "10.64898/2026.12.08.772281")
