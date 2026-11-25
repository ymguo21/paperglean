"""Canonical venue IDs, paper metadata, and ingestion sources."""

from typing import NamedTuple

from paperglean.models import Bucket, Paper


class Venue(NamedTuple):
    bucket: Bucket
    name: str | None
    source: str


VENUES = {
    "arxiv": Venue(Bucket.ARXIV, None, "arxiv"),
    "iclr": Venue(Bucket.CONFERENCE, "ICLR", "openreview"),
    "icml": Venue(Bucket.CONFERENCE, "ICML", "openreview"),
    "neurips": Venue(Bucket.CONFERENCE, "NeurIPS", "openreview"),
    "colt": Venue(Bucket.CONFERENCE, "COLT", "pmlr"),
    "jmlr": Venue(Bucket.JOURNAL, "JMLR", "jmlr"),
    "natmi": Venue(Bucket.JOURNAL, "Nature Machine Intelligence", "nature"),
}

_VENUE_IDS = {(venue.bucket, venue.name): key for key, venue in VENUES.items()}


def venue_id_for(bucket: str | None, name: str | None) -> str | None:
    return _VENUE_IDS.get((bucket, None if bucket == Bucket.ARXIV else name))


def venue_id(paper: Paper) -> str | None:
    return venue_id_for(paper.bucket, paper.venue)
