"""bioRxiv full text from bioRxiv's requester-pays bucket `biorxiv-src-monthly` (us-east-1).

bioRxiv's website refuses scripted full-text requests, so the official bulk copy is read instead. Every
request is signed with the reader's AWS keys (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, optional
`AWS_SESSION_TOKEN`) and charged to the reader's account (`x-amz-request-payer: requester`); an archive is
read by byte ranges, its directory and its XML only, so one paper costs a few hundred kilobytes.

UNVERIFIED LAYOUT. Nobody here has listed this bucket yet (the owner's AWS account could not read other
accounts' buckets on 2026-12-12). `MecaIndex` holds everything that depends on the layout, built to these
unconfirmed leads:

- archives are `Current_Content/<Month>_<Year>/<uuid>.meca`, one ZIP per preprint version, holding JATS XML,
  a PDF and figures;
- the key does not contain the DOI, so the index reads each archive's directory and XML to learn its DOI;
- an archive lands in the folder of the month it was posted in, or the next.

When the bucket can be listed, check these leads and adapt `MecaIndex` alone; the signing, range reads and
JATS conversion do not depend on them.
"""

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from xml.etree import ElementTree

from .download import ExtractionError
from .models import SourceRecord
from .s3 import S3, Credentials, Listed, members, read_member

BUCKET = "biorxiv-src-monthly"
REGION = "us-east-1"
HOST = f"{BUCKET}.s3.amazonaws.com"
ROOT = "Current_Content/"
KEYS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")
DOI_PREFIXES = ("10.1101/", "10.64898/")  # bioRxiv's DOIs; 10.64898 since 2026
INSPECT_LIMIT = 200  # archives one lookup may open before giving up (each costs a few hundred kilobytes)
_DOI_DATE = re.compile(r"^10\.(?:1101|64898)/(\d{4})\.(\d{2})\.(\d{2})\.")
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")
_SIDE_FILES = {"manifest.xml", "directives.xml", "transfer.xml"}


def preprint_doi(record: SourceRecord) -> str | None:
    """The bioRxiv DOI of a record: its preprint DOI, or its own DOI when that is bioRxiv's."""
    for value in (record.preprint_doi, record.doi):
        if value and value.strip().lower().startswith(DOI_PREFIXES):
            return value.strip().lower()
    return None


def credentials(env) -> Credentials:
    """The reader's AWS keys, or an `ExtractionError` naming the variables to set (never their values)."""
    access, secret = env.get("AWS_ACCESS_KEY_ID"), env.get("AWS_SECRET_ACCESS_KEY")
    if not access or not secret:
        raise ExtractionError(
            "bioRxiv's bucket is requester-pays: set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY "
            "(and AWS_SESSION_TOKEN for temporary keys) to read it"
        )
    return Credentials(access, secret, env.get("AWS_SESSION_TOKEN") or None)


def posted_on(doi: str, fallback: date | None) -> date | None:
    """When the preprint was submitted, from the date in its DOI, else `fallback`."""
    if match := _DOI_DATE.match(doi):
        try:
            return date(int(match[1]), int(match[2]), int(match[3]))
        except ValueError:
            pass
    return fallback


def month_folder(day: date) -> str:
    return f"{ROOT}{_MONTHS[day.month - 1]}_{day.year}/"


@dataclass(frozen=True)
class Archive:
    """One preprint version's archive: where it is, its size, its DOI and the XML and PDF members in it."""

    key: str
    size: int
    doi: str | None
    xml: str | None
    pdf: str | None


class MecaIndex:
    """Find a DOI's archive in the bucket (UNVERIFIED layout, see the module docstring).

    The index maps every archive opened so far to its DOI and members, kept as JSON in `path` and shared by
    later lookups, so each archive is opened once. A lookup lists the folders of the months the preprint was
    posted in and after, answers from the index when it can, and otherwise opens the archives not indexed
    yet, those modified closest to the posting date first, up to INSPECT_LIMIT.
    """

    def __init__(self, bucket: S3, path: Path):
        self.bucket = bucket
        self.path = path
        try:
            self.entries: dict[str, dict] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        except (OSError, ValueError):
            self.entries = {}

    def find(self, doi: str, posted: date | None) -> Archive | None:
        doi = doi.lower()
        days = [posted] if posted else []
        if posted:
            days.append(date(posted.year + posted.month // 12, posted.month % 12 + 1, 1))
        opened = 0
        for day in days:
            listed = [item for item in self.bucket.listing(month_folder(day))[0] if item.key.lower().endswith(".meca")]
            for item in listed:
                entry = self.entries.get(item.key)
                if entry and entry.get("doi") == doi:
                    return Archive(**entry)
            pending = sorted(
                (item for item in listed if item.key not in self.entries),
                key=lambda item: abs((item.modified.date() - posted).days),
            )
            for item in pending:
                if opened >= INSPECT_LIMIT:
                    return None
                opened += 1
                archive = self.inspect(item)
                if archive.doi == doi:
                    return archive
        return None

    def inspect(self, item: Listed) -> Archive:
        """Open one archive's directory and XML, and record its DOI in the index."""
        reader = self.bucket.reader(item.key, item.size)
        names = [info for info in members(reader)]
        xml = max(
            (info for info in names if info.filename.lower().endswith(".xml")
             and info.filename.rsplit("/", 1)[-1].lower() not in _SIDE_FILES),
            key=lambda info: info.file_size, default=None,
        )
        pdf = max((info for info in names if info.filename.lower().endswith(".pdf")),
                  key=lambda info: info.file_size, default=None)
        doi = _article_doi(read_member(reader, xml.filename)) if xml is not None else None
        archive = Archive(item.key, item.size, doi, xml.filename if xml else None, pdf.filename if pdf else None)
        self.entries[item.key] = asdict(archive)
        self._save()
        return archive

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=self.path.parent, delete=False, encoding="utf-8") as pending:
            json.dump(self.entries, pending)
        os.replace(pending.name, self.path)


def _article_doi(content: bytes) -> str | None:
    try:
        root = ElementTree.fromstring(content)
    except ElementTree.ParseError:
        return None
    for node in root.iter():
        if node.tag.rsplit("}", 1)[-1] == "article-id" and node.get("pub-id-type") == "doi" and node.text:
            return node.text.strip().lower()
    return None
