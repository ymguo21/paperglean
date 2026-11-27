"""Canonical venue IDs of stored papers, resolved through the venue registry."""

from paperglean.models import Paper
from paperglean.sources import registry


def venue_id_for(bucket: str | None, name: str | None) -> str | None:
    return registry.id_for(bucket, name)


def venue_id(paper: Paper) -> str | None:
    return venue_id_for(paper.bucket, paper.venue)
