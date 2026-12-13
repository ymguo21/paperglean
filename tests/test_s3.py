"""Signed S3 reads (paperglean.papers.s3), offline: AWS's documented signatures and ZIP members by byte range."""

import io
import random
import zipfile
from datetime import UTC, datetime

import httpx
import pytest

from paperglean.papers import s3
from paperglean.papers.download import ExtractionError, TransientPDFError

# The example credentials and signatures of AWS's "Signature Version 4: examples" for S3 (GET object with a range,
# GET ?lifecycle, and a listing with max-keys and prefix), all dated 20130524T000000Z in us-east-1.
EXAMPLE = s3.Credentials("AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")
BASE = {"host": "examplebucket.s3.amazonaws.com", "x-amz-content-sha256": s3.EMPTY_SHA256,
        "x-amz-date": "20130524T000000Z"}


@pytest.mark.parametrize(("path", "query", "headers", "signature"), [
    ("/test.txt", {}, {**BASE, "range": "bytes=0-9"}, "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"),
    ("/", {"lifecycle": ""}, BASE, "fea454ca298b7da1c68078a5d1bdbfbbe0d65c699e0f91ac7a200a0136783543"),
    ("/", {"max-keys": "2", "prefix": "J"}, BASE, "34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7"),
])
def test_signatures_match_the_aws_documentation(path, query, headers, signature):
    value = s3.authorization("GET", path, query, headers, access_key=EXAMPLE.access_key,
                             secret_key=EXAMPLE.secret_key, region="us-east-1")
    assert value.endswith(f"Signature={signature}")
    assert value.startswith(f"AWS4-HMAC-SHA256 Credential={EXAMPLE.access_key}/20130524/us-east-1/s3/aws4_request,")
    assert "SignedHeaders=" + ";".join(sorted(headers)) in value


def _archive() -> bytes:
    article = ('<article><front><article-meta><article-id pub-id-type="doi">10.1101/2099.01.01.123456</article-id>'
               '<title-group><article-title>A preprint</article-title></title-group></article-meta></front><body>'
               + "<sec><title>Results</title><p>text</p></sec>" * 4000 + "</body></article>")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("content/123456.pdf", random.Random(0).randbytes(900_000))
        archive.writestr("content/123456.xml", article)
        archive.writestr("content/figure1.tif", random.Random(1).randbytes(700_000))
        archive.writestr("manifest.xml", "<manifest><item>10.1101/2099.01.01.123456</item></manifest>")
    return buffer.getvalue()


def test_a_member_is_read_through_a_few_ranges():
    data, calls = _archive(), []

    def fetch(start, end):
        calls.append((start, end))
        return data[start:end + 1]

    archive = s3.RangeFile(fetch, len(data))
    names = [item.filename for item in s3.members(archive)]
    assert names == ["content/123456.pdf", "content/123456.xml", "content/figure1.tif", "manifest.xml"]
    xml = s3.read_member(archive, "content/123456.xml")
    assert xml.startswith(b"<article>") and b"10.1101/2099.01.01.123456" in xml
    assert len(calls) <= 3 and sum(end - start + 1 for start, end in calls) < len(data) // 4
    with pytest.raises(ExtractionError, match="cannot read missing.xml"):
        s3.read_member(archive, "missing.xml")
    with pytest.raises(ExtractionError, match="exceeds"):
        s3.read_member(archive, "content/123456.pdf", limit=1000)
    with pytest.raises(ExtractionError, match="not a readable ZIP"):
        s3.members(s3.RangeFile(lambda start, end: b"x" * (end - start + 1), 5000))


LISTING = b"""<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
<IsTruncated>{truncated}</IsTruncated>{token}<Contents><Key>{key}</Key><LastModified>2026-12-01T10:00:00.000Z</LastModified>
<Size>1234</Size></Contents><CommonPrefixes><Prefix>Current_Content/</Prefix></CommonPrefixes></ListBucketResult>"""


def test_requests_are_signed_paid_by_the_requester_and_listings_follow_tokens():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if "continuation-token" in request.url.params:
            body = LISTING.replace(b"{truncated}", b"false").replace(b"{token}", b"").replace(b"{key}", b"b.meca")
        else:
            body = (LISTING.replace(b"{truncated}", b"true")
                    .replace(b"{token}", b"<NextContinuationToken>t/1</NextContinuationToken>").replace(b"{key}", b"a.meca"))
        return httpx.Response(200, content=body)

    credentials = s3.Credentials("AKIDEXAMPLE", "secret", "session")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        bucket = s3.S3(client, "biorxiv-src-monthly", "us-east-1", credentials, requester_pays=True,
                       now=lambda: datetime(2026, 12, 12, tzinfo=UTC))
        objects, prefixes = bucket.listing("Current_Content/", delimiter="/")
    assert [item.key for item in objects] == ["a.meca", "b.meca"] and objects[0].size == 1234
    assert prefixes == ["Current_Content/", "Current_Content/"]
    first, second = requests
    assert first.url.host == "biorxiv-src-monthly.s3.amazonaws.com"
    assert first.headers["x-amz-request-payer"] == "requester" and first.headers["x-amz-security-token"] == "session"
    assert first.headers["x-amz-date"] == "20261212T000000Z"
    assert "SignedHeaders=host;x-amz-content-sha256;x-amz-date;x-amz-request-payer;x-amz-security-token" in (
        first.headers["authorization"])
    assert second.url.params["continuation-token"] == "t/1"
    assert "secret" not in repr(credentials) and "AKIDEXAMPLE" not in repr(credentials)


@pytest.mark.parametrize(("status", "error"), [(403, ExtractionError), (503, TransientPDFError)])
def test_errors_name_the_bucket_and_s3_code_but_no_credentials(status, error):
    body = b"<Error><Code>AccessDenied</Code><Message>no</Message></Error>"
    transport = httpx.MockTransport(lambda request: httpx.Response(status, content=body))
    with httpx.Client(transport=transport) as client:
        bucket = s3.S3(client, "biorxiv-src-monthly", "us-east-1", s3.Credentials("AKIDEXAMPLE", "secret"))
        with pytest.raises(error) as failure:
            bucket.get("Current_Content/x.meca", byte_range=(0, 9))
    message = str(failure.value)
    assert message.startswith(f"S3 biorxiv-src-monthly: HTTP {status} AccessDenied")
    assert "AKIDEXAMPLE" not in message and "secret" not in message
