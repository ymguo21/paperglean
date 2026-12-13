"""Signed reads from Amazon S3 with the standard library and httpx: object listings, byte ranges, ZIP members.

`authorization` computes an AWS Signature Version 4 for a GET with an empty body. `S3` sends signed GET
requests to one bucket, optionally as the requester who pays for them (`x-amz-request-payer`), lists keys
under a prefix, and reads byte ranges. `RangeFile` lets `zipfile` read an archive's directory and one member
through a few ranges, so a member can be read without downloading the whole archive.

Credentials are passed in and never logged or put in error messages.
"""

import hashlib
import hmac
import io
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import quote
from xml.etree import ElementTree

import httpx

from .download import ExtractionError, TransientPDFError
from .errors import retryable_status

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
TAIL = 64 * 1024  # bytes read from an archive's end, where the ZIP directory is
BLOCK = 256 * 1024  # the smallest range read for a member


def _quote(value: str, safe: str = "-_.~") -> str:
    return quote(value, safe=safe)


def canonical_query(query: dict[str, str]) -> str:
    return "&".join(f"{_quote(name)}={_quote(value)}" for name, value in sorted(query.items()))


def authorization(
    method: str, path: str, query: dict[str, str], headers: dict[str, str], *, access_key: str, secret_key: str,
    region: str,
) -> str:
    """The SigV4 `Authorization` header value for an S3 request with an empty body.

    `headers` are the signed headers, lowercase, including `host`, `x-amz-date` and `x-amz-content-sha256`.
    """
    stamp = headers["x-amz-date"]
    names = sorted(headers)
    canonical = "\n".join((
        method, _quote(path, "/-_.~"), canonical_query(query),
        "".join(f"{name}:{' '.join(headers[name].split())}\n" for name in names),
        ";".join(names), headers["x-amz-content-sha256"],
    ))
    scope = f"{stamp[:8]}/{region}/s3/aws4_request"
    to_sign = "\n".join(("AWS4-HMAC-SHA256", stamp, scope, hashlib.sha256(canonical.encode()).hexdigest()))
    key = f"AWS4{secret_key}".encode()
    for part in (stamp[:8], region, "s3", "aws4_request"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    return f"AWS4-HMAC-SHA256 Credential={access_key}/{scope},SignedHeaders={';'.join(names)},Signature={signature}"


@dataclass(frozen=True)
class Credentials:
    access_key: str
    secret_key: str
    session_token: str | None = None

    def __repr__(self) -> str:  # never show the keys
        return "Credentials(...)"


@dataclass(frozen=True)
class Listed:
    key: str
    size: int
    modified: datetime


class S3:
    """Signed GET requests to one bucket in one region, through a caller's (paced) client."""

    def __init__(
        self, client: httpx.Client, bucket: str, region: str, credentials: Credentials, *,
        requester_pays: bool = False, now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self.client = client
        self.bucket = bucket
        self.region = region
        self.credentials = credentials
        self.requester_pays = requester_pays
        self.now = now
        self.host = f"{bucket}.s3.amazonaws.com" if region == "us-east-1" else f"{bucket}.s3.{region}.amazonaws.com"

    def get(self, key: str = "", query: dict[str, str] | None = None, *, byte_range: tuple[int, int] | None = None,
            ) -> bytes:
        """The object (or the bucket listing when `key` is empty), or bytes `start..end` inclusive of it."""
        path, query = "/" + key, dict(query or {})
        headers = {
            "host": self.host, "x-amz-content-sha256": EMPTY_SHA256,
            "x-amz-date": self.now().strftime("%Y%m%dT%H%M%SZ"),
        }
        if self.requester_pays:
            headers["x-amz-request-payer"] = "requester"
        if self.credentials.session_token:
            headers["x-amz-security-token"] = self.credentials.session_token
        if byte_range is not None:
            headers["range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
        sent = {name: value for name, value in headers.items() if name != "host"}
        sent["authorization"] = authorization(
            "GET", path, query, headers, access_key=self.credentials.access_key,
            secret_key=self.credentials.secret_key, region=self.region,
        )
        url = f"https://{self.host}{_quote(path, '/-_.~')}" + (f"?{canonical_query(query)}" if query else "")
        try:
            response = self.client.get(url, headers=sent)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            code = _error_code(exc.response.content)
            error = TransientPDFError if retryable_status(status) else ExtractionError
            raise error(f"S3 {self.bucket}: HTTP {status}{f' {code}' if code else ''}", status=status) from None
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            raise TransientPDFError(f"S3 {self.bucket}: {type(exc).__name__}") from None
        return response.content

    def listing(self, prefix: str, *, delimiter: str | None = None, pages: int = 50) -> tuple[list[Listed], list[str]]:
        """Objects and common prefixes under `prefix`, following continuation tokens for at most `pages` pages."""
        objects: list[Listed] = []
        prefixes: list[str] = []
        token = None
        for _ in range(pages):
            query = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
            if delimiter:
                query["delimiter"] = delimiter
            if token:
                query["continuation-token"] = token
            try:
                root = ElementTree.fromstring(self.get("", query))
                for item in root.iter(f"{_NS}Contents"):
                    objects.append(Listed(
                        item.findtext(f"{_NS}Key") or "", int(item.findtext(f"{_NS}Size") or 0),
                        datetime.fromisoformat((item.findtext(f"{_NS}LastModified") or "").replace("Z", "+00:00")),
                    ))
            except (ElementTree.ParseError, ValueError):
                raise TransientPDFError(f"S3 {self.bucket}: invalid listing") from None
            prefixes.extend(node.findtext(f"{_NS}Prefix") or "" for node in root.iter(f"{_NS}CommonPrefixes"))
            token = root.findtext(f"{_NS}NextContinuationToken")
            if root.findtext(f"{_NS}IsTruncated") != "true" or not token:
                break
        return objects, prefixes

    def reader(self, key: str, size: int) -> "RangeFile":
        return RangeFile(lambda start, end: self.get(key, byte_range=(start, end)), size)


def _error_code(content: bytes) -> str:
    try:
        return ElementTree.fromstring(content).findtext("Code") or ""
    except ElementTree.ParseError:
        return ""


class RangeFile(io.RawIOBase):
    """A read-only, seekable file over byte ranges: `fetch(start, end)` returns bytes start..end inclusive.

    The archive's last TAIL bytes are read first, since the ZIP directory is at the end; other reads take at
    least BLOCK bytes, and blocks already read are reused.
    """

    def __init__(self, fetch: Callable[[int, int], bytes], size: int):
        super().__init__()
        self.fetch, self.size, self.pos = fetch, size, 0
        start = max(0, size - TAIL)
        self.blocks: list[tuple[int, bytes]] = [(start, fetch(start, size - 1))] if size else []

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def read(self, count: int | None = -1) -> bytes:
        if count is None or count < 0:
            count = self.size - self.pos
        count = max(0, min(count, self.size - self.pos))
        if not count:
            return b""
        for start, data in self.blocks:
            if start <= self.pos and self.pos + count <= start + len(data):
                break
        else:
            start = self.pos
            data = self.fetch(start, min(self.size, start + max(count, BLOCK)) - 1)
            self.blocks.append((start, data))
        chunk = data[self.pos - start:self.pos - start + count]
        self.pos += len(chunk)
        return chunk

    def readinto(self, buffer) -> int:
        chunk = self.read(len(buffer))
        buffer[:len(chunk)] = chunk
        return len(chunk)


def members(archive: RangeFile) -> list[zipfile.ZipInfo]:
    """The archive's members, from its directory only."""
    try:
        return zipfile.ZipFile(archive).infolist()
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise ExtractionError(f"not a readable ZIP archive ({type(exc).__name__})") from None


def read_member(archive: RangeFile, name: str, *, limit: int = 50 * 1024 * 1024) -> bytes:
    """One member's bytes, reading only the ranges it needs; refuse members larger than `limit`."""
    try:
        with zipfile.ZipFile(archive) as opened:
            info = opened.getinfo(name)
            if info.file_size > limit:
                raise ExtractionError(f"{name} exceeds {limit} bytes")
            return opened.read(info)
    except (zipfile.BadZipFile, KeyError, OSError, EOFError) as exc:
        raise ExtractionError(f"cannot read {name} from the archive ({type(exc).__name__})") from None
