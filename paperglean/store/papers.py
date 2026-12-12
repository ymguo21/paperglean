"""Queries on the papers table: deduplication, the paper lifecycle, and pool counts."""

import json
import re
import sqlite3
from collections.abc import Iterable, Iterator
from datetime import date
from typing import Any

from paperglean.models import Bucket, DecisionType, Paper, SourceRecord, Status
from paperglean.papers.titles import normalize_title
from paperglean.store.base import CHUNK, StoreBase
from paperglean.store.encoding import placeholders, utc_now
from paperglean.store.records import PaperLinks, Upserted

STATUS_TRANSITIONS = {
    Status.INGESTED: frozenset({Status.EMBEDDED}),
    Status.EMBEDDED: frozenset({
        Status.AGED_OUT,
        Status.EXTRACT_FAILED,
        Status.SCREEN_FAILED,
        Status.REJECTED,
        Status.CARDED,
    }),
    Status.AGED_OUT: frozenset({Status.EMBEDDED}),
    Status.EXTRACT_FAILED: frozenset(),
    Status.SCREEN_FAILED: frozenset(),
    Status.REJECTED: frozenset(),
    Status.CARDED: frozenset(),
}

# A journal or conference record replaces a feed paper's metadata; between feeds, the first one stays.
_BUCKET_PRIORITY = {Bucket.FEED: 0, Bucket.JOURNAL: 1, Bucket.CONFERENCE: 2}
# The rules that make two records the same paper, in the order that decides between stored papers they disagree on:
# identifiers first (a DOI names one work), the preprint link next, the normalized title last.
MATCH_RULES = ("doi", "arxiv", "openreview", "pmid", "preprint", "title")
IDENTIFIER_COLUMNS = ("arxiv_id", "doi", "openreview_id", "pmid", "pmcid", "preprint_doi")


def _clean(value: str | None) -> str | None:
    value = (value or "").strip()
    return value or None


def _fold(value: str | None) -> str | None:
    return value.strip().casefold() if value and value.strip() else None


def _unversioned(value: str | None) -> str | None:
    return re.sub(r"v[0-9]+$", "", value.strip()) if value and value.strip() else None


class InvalidStatusTransition(ValueError):
    """The requested state change violates the paper lifecycle."""


def _paper(row: sqlite3.Row) -> Paper:
    data = dict(row)
    data.pop("seed_only")
    data["authors"] = tuple(json.loads(data.pop("authors_json")))
    data["paper_date"] = date.fromisoformat(data["paper_date"])
    data["bucket"] = Bucket(data["bucket"])
    data["status"] = Status(data["status"])
    if data["decision_type"] is not None:
        data["decision_type"] = DecisionType(data["decision_type"])
    return Paper(**data)


class PaperQueries(StoreBase):
    """Papers and their lifecycle."""

    def get_paper(self, paper_id: int) -> Paper | None:
        row = self.conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
        return _paper(row) if row else None

    def find_paper_by_title(self, title: str) -> Paper | None:
        row = self.conn.execute(
            "SELECT * FROM papers WHERE norm_title = ?", (normalize_title(title),)
        ).fetchone()
        return _paper(row) if row else None

    def find_paper_id_by_arxiv_id(self, arxiv_id: str) -> int | None:
        """Return the paper with this unversioned arXiv id, preferring an exact match over a versioned one."""
        row = self.conn.execute(
            """SELECT id FROM papers WHERE arxiv_id = ? OR arxiv_id GLOB ?
               ORDER BY arxiv_id = ? DESC, id LIMIT 1""",
            (arxiv_id, f"{arxiv_id}v[0-9]*", arxiv_id),
        ).fetchone()
        return row["id"] if row else None

    def find_paper_id_by_doi(self, doi: str) -> int | None:
        """Return the paper with this DOI (DOIs compare case-insensitively), the lowest id first."""
        row = self.conn.execute(
            "SELECT id FROM papers WHERE doi = ? COLLATE NOCASE ORDER BY id LIMIT 1", (doi.strip(),),
        ).fetchone()
        return row["id"] if row else None

    def venue_facts(self) -> list[dict[str, Any]]:
        """For every paper: id, bucket, venue, venue_year, rating_mean, decision_type and paper_date, by id."""
        return [dict(row) for row in self.conn.execute(
            "SELECT id, bucket, venue, venue_year, rating_mean, decision_type, paper_date FROM papers ORDER BY id",
        )]

    def iter_papers(self, *, status: Status | None = None) -> Iterator[Paper]:
        if status is None:
            rows = self.conn.execute("SELECT * FROM papers ORDER BY id")
        else:
            rows = self.conn.execute("SELECT * FROM papers WHERE status = ? ORDER BY id", (status,))
        for row in rows:
            yield _paper(row)

    def paper_links(self, paper_id: int) -> PaperLinks | None:
        """Return a paper's identifiers; reads only columns every schema version has."""
        row = self.conn.execute(
            "SELECT arxiv_id, doi, openreview_id, title, pdf_url FROM papers WHERE id = ?", (paper_id,)
        ).fetchone()
        return PaperLinks(**row) if row else None

    def paper_source_ids(self, paper_id: int) -> dict[str, str]:
        """A paper's PubMed, PMC and preprint identifiers that are set (keys `pmid`, `pmcid`, `preprint_doi`).

        Reads the whole row, so it also works on a read-only database from before schema version 8, which has none.
        """
        row = self.conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
        data = dict(row) if row else {}
        return {name: data[name] for name in ("pmid", "pmcid", "preprint_doi") if data.get(name)}

    def paper_titles(self, paper_ids: Iterable[int] | None = None) -> dict[int, str]:
        """Map paper ids to titles: every paper, or only the given ones."""
        if paper_ids is None:
            return {row[0]: row[1] for row in self.conn.execute("SELECT id, title FROM papers")}
        ids = list(paper_ids)
        titles = {}
        for start in range(0, len(ids), CHUNK):
            chunk = ids[start:start + CHUNK]
            titles.update(self.conn.execute(
                f"SELECT id, title FROM papers WHERE id IN ({placeholders(chunk)})", chunk,
            ).fetchall())
        return titles

    def map_paper_rows(self, paper_ids: Iterable[int]) -> dict[int, dict[str, Any]]:
        """Titles, links and venues for map nodes, without abstracts or source metadata."""
        ids = list(paper_ids)
        papers = {}
        for start in range(0, len(ids), CHUNK):
            chunk = ids[start:start + CHUNK]
            papers.update((row["id"], dict(row)) for row in self.conn.execute(
                f"SELECT id, title, url, venue, bucket FROM papers WHERE id IN ({placeholders(chunk)})", chunk,
            ))
        return papers

    def count_papers(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]

    def count_pool_papers(self) -> int:
        """Embedded papers that came from a listing, not only from seed resolution."""
        return self.conn.execute(
            "SELECT COUNT(*) FROM papers WHERE status = 'embedded' AND seed_only = 0"
        ).fetchone()[0]

    def embedded_paper_buckets(self) -> list[tuple[int, str]]:
        """(paper id, bucket) for every embedded paper."""
        return [tuple(row) for row in self.conn.execute("SELECT id, bucket FROM papers WHERE status = 'embedded'")]

    def paper_status_counts(self) -> dict[str, int]:
        return dict(self.conn.execute("SELECT status, COUNT(*) FROM papers GROUP BY status"))

    def rejected_and_failed_counts(self) -> list[dict[str, Any]]:
        """Rows of status, reason and count for papers that will not become cards."""
        return [dict(row) for row in self.conn.execute(
            """
            SELECT status, status_detail AS reason, COUNT(*) AS count FROM papers
            WHERE status IN ('rejected', 'extract_failed', 'screen_failed')
            GROUP BY status, status_detail ORDER BY status, count DESC
            """
        )]

    def venue_paper_counts(self) -> list[tuple[str, str | None, int | None, int]]:
        """(bucket, venue, venue year, papers) for listed papers, excluding seed-only ones."""
        return [tuple(row) for row in self.conn.execute(
            "SELECT bucket, venue, venue_year, COUNT(*) FROM papers WHERE NOT seed_only "
            "GROUP BY bucket, venue, venue_year"
        )]

    def imported_venues(self) -> list[tuple[str, str | None]]:
        """Distinct (bucket, venue) pairs of listed journal and conference papers."""
        return [tuple(row) for row in self.conn.execute(
            "SELECT DISTINCT bucket, venue FROM papers WHERE bucket != ? AND seed_only = 0", (Bucket.FEED,)
        )]

    def upsert_paper(self, record: SourceRecord, *, seed_only: bool = False) -> int:
        """Store a record as a new paper or attach it to the stored paper it matches (`upsert_paper_match`)."""
        return self.upsert_paper_match(record, seed_only=seed_only).paper_id

    def _matches(self, record: SourceRecord, title_key: str, arxiv: str | None) -> list[tuple[str, int]]:
        """Each matching rule that points at a stored paper, with that paper's id, in `MATCH_RULES` order."""
        doi, preprint = _clean(record.doi), _clean(record.preprint_doi)
        openreview, pmid = _clean(record.openreview_id), _clean(record.pmid)
        # One indexed lookup per identifier the record has, joined by UNION (an OR of them scans the table).
        lookups = ["norm_title = :title"]
        for value, conditions in (
            (doi, ("doi = :doi COLLATE NOCASE", "preprint_doi = :doi COLLATE NOCASE")),
            (preprint, ("doi = :preprint COLLATE NOCASE", "preprint_doi = :preprint COLLATE NOCASE")),
            (arxiv, ("arxiv_id = :arxiv", "arxiv_id GLOB :arxiv_versions")),
            (openreview, ("openreview_id = :openreview",)),
            (pmid, ("pmid = :pmid",)),
        ):
            if value:
                lookups.extend(conditions)
        columns = "id, norm_title, doi, arxiv_id, openreview_id, pmid, preprint_doi"
        rows = self.conn.execute(
            " UNION ".join(f"SELECT {columns} FROM papers WHERE {condition}" for condition in lookups) + " ORDER BY id",
            {"title": title_key, "doi": doi, "preprint": preprint, "arxiv": arxiv,
             "arxiv_versions": f"{arxiv}v[0-9]*", "openreview": openreview, "pmid": pmid},
        ).fetchall()
        found = []
        for rule in MATCH_RULES:
            for row in rows:
                stored_doi, stored_preprint = _fold(row["doi"]), _fold(row["preprint_doi"])
                if (
                    rule == "doi" and doi and _fold(doi) == stored_doi
                    or rule == "arxiv" and arxiv and _unversioned(row["arxiv_id"]) == arxiv
                    or rule == "openreview" and openreview and row["openreview_id"] == openreview
                    or rule == "pmid" and pmid and row["pmid"] == pmid
                    or rule == "preprint" and (
                        preprint and _fold(preprint) in {stored_doi, stored_preprint}
                        or doi and _fold(doi) == stored_preprint
                    )
                    or rule == "title" and row["norm_title"] == title_key
                ):
                    found.append((rule, row["id"]))
                    break
        return found

    def upsert_paper_match(self, record: SourceRecord, *, seed_only: bool = False) -> Upserted:
        """Insert the record as a new paper, or merge it into the stored paper it matches.

        Two records are the same paper when their normalized titles are equal, when their DOI, arXiv ID,
        OpenReview ID or PMID is equal, or when one names the other as its preprint (a PubMed `UpdateOf`
        entry, or the journal DOI a bioRxiv record gives). The rules are tried in `MATCH_RULES` order. When
        they point at different stored papers, the record is merged into the paper the first rule found;
        the others are left untouched and reported in `conflicts`, and the record's identifiers and title
        that another stored paper already holds are not copied, so one identifier keeps naming one paper.
        A journal or conference record replaces a feed paper's metadata (bucket priority).
        """
        title_key = normalize_title(record.title)
        if not title_key:
            raise ValueError("Paper title must contain alphanumeric characters after normalization")
        now = utc_now()
        arxiv = record.arxiv_id or (record.source_id if record.source == "arxiv" else None)
        metadata = {
            "title": record.title,
            "abstract": record.abstract,
            "authors_json": json.dumps(record.authors, ensure_ascii=False),
            "paper_date": record.paper_date.isoformat(),
            "bucket": str(Bucket(record.bucket)),
            "url": record.url,
            "pdf_url": record.pdf_url,
            "arxiv_id": arxiv,
            "doi": _clean(record.doi),
            "openreview_id": record.openreview_id,
            "pmid": _clean(record.pmid),
            "pmcid": _clean(record.pmcid),
            "preprint_doi": _clean(record.preprint_doi),
            "venue": record.venue,
            "venue_year": record.venue_year,
            "decision_raw": record.decision_raw,
            "decision_type": record.decision_type,
            "rating_mean": record.rating_mean,
        }
        with self.transaction() as conn:
            matches = self._matches(record, title_key, _unversioned(arxiv))
            if not matches:
                paper_id = conn.execute(
                    """
                    INSERT INTO papers (
                        norm_title, title, abstract, authors_json, paper_date, first_seen_at,
                        bucket, url, pdf_url, arxiv_id, doi, openreview_id, pmid, pmcid, preprint_doi,
                        venue, venue_year, decision_raw, decision_type, rating_mean, seed_only, status, updated_at
                    ) VALUES (
                        :norm_title, :title, :abstract, :authors_json, :paper_date, :now,
                        :bucket, :url, :pdf_url, :arxiv_id, :doi, :openreview_id, :pmid, :pmcid, :preprint_doi,
                        :venue, :venue_year, :decision_raw, :decision_type, :rating_mean, :seed_only, 'ingested', :now
                    ) RETURNING id
                    """,
                    {**metadata, "norm_title": title_key, "now": now, "seed_only": seed_only},
                ).fetchone()["id"]
                return Upserted(paper_id=paper_id, status=None)
            paper_id = matches[0][1]
            conflicts = tuple(dict.fromkeys(other for _, other in matches if other != paper_id))
            existing = conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
            if conflicts:
                metadata = self._without_others(metadata, title_key, paper_id)
            promoted = self._merge_metadata(existing, metadata, now, seed_only=seed_only)
            if promoted and existing["status"] == Status.AGED_OUT:
                self.set_status(paper_id, Status.EMBEDDED, "new journal or conference source")
        return Upserted(paper_id=paper_id, status=existing["status"], conflicts=conflicts)

    def _without_others(self, metadata: dict[str, Any], title_key: str, paper_id: int) -> dict[str, Any]:
        """The record's metadata without the identifiers and title another stored paper already holds."""
        metadata = dict(metadata)
        for column in IDENTIFIER_COLUMNS:
            value = metadata.get(column)
            if value and self.conn.execute(
                f"SELECT EXISTS (SELECT 1 FROM papers WHERE id != ? AND {column} = ? COLLATE NOCASE)",
                (paper_id, value),
            ).fetchone()[0]:
                metadata[column] = None
        if self.conn.execute(
            "SELECT EXISTS (SELECT 1 FROM papers WHERE id != ? AND norm_title = ?)", (paper_id, title_key),
        ).fetchone()[0]:
            metadata.pop("title")
        return metadata

    def _merge_metadata(
        self, existing: sqlite3.Row, incoming: dict[str, Any], now: str, *, seed_only: bool
    ) -> bool:
        previous_rank = _BUCKET_PRIORITY[existing["bucket"]]
        incoming_rank = _BUCKET_PRIORITY[incoming["bucket"]]
        promoted = incoming_rank > previous_rank
        source_replaced = existing["seed_only"] and not seed_only and incoming_rank >= previous_rank
        same_venue = incoming_rank == previous_rank and (
            incoming["venue"], incoming["venue_year"]
        ) == (existing["venue"], existing["venue_year"])
        portable = {"abstract", "authors_json", "pdf_url", *IDENTIFIER_COLUMNS}
        changes = {"seed_only": 0} if source_replaced else {}
        for name, value in incoming.items():
            missing = existing[name] in (None, "", "[]")
            if (promoted or source_replaced) and (name not in portable or value not in (None, "", "[]")):
                changes[name] = value
            elif same_venue and name in {"decision_raw", "decision_type", "rating_mean"} and value is not None:
                changes[name] = value
            elif missing and (same_venue or name in portable):
                changes[name] = value
        changes = {name: value for name, value in changes.items() if value != existing[name]}
        if "title" in changes:
            # The dedup key follows the title. No other paper holds the new key: it would have matched by title,
            # and `_without_others` drops a title another paper holds.
            changes["norm_title"] = normalize_title(changes["title"])
            if changes["norm_title"] == existing["norm_title"]:
                del changes["norm_title"]
        if changes:
            changes["updated_at"] = now
            updates = ", ".join(f"{name} = ?" for name in changes)
            self.conn.execute(
                f"UPDATE papers SET {updates} WHERE id = ?", (*changes.values(), existing["id"])
            )
        return promoted

    def card_rejected_paper(self, paper_id: int) -> None:
        """Move a `rejected` paper to `carded`: only re-gating does this, when its Screening passes a lowered floor.

        `STATUS_TRANSITIONS` keeps `rejected` terminal for every other path.
        """
        with self.transaction() as conn:
            row = conn.execute("SELECT status FROM papers WHERE id = ?", (paper_id,)).fetchone()
            if row is None:
                raise KeyError(paper_id)
            if row["status"] != Status.REJECTED:
                raise InvalidStatusTransition(f"Paper {paper_id}: {row['status']} -> {Status.CARDED} (not rejected)")
            conn.execute(
                "UPDATE papers SET status = ?, status_detail = NULL, updated_at = ? WHERE id = ?",
                (Status.CARDED, utc_now(), paper_id),
            )

    def set_status(self, paper_id: int, to: Status, detail: str | None = None) -> None:
        """Apply a legal lifecycle transition."""
        to = Status(to)
        with self.transaction() as conn:
            row = conn.execute("SELECT status, bucket FROM papers WHERE id = ?", (paper_id,)).fetchone()
            if row is None:
                raise KeyError(paper_id)
            current = Status(row["status"])
            if current == to:
                return
            if (
                to not in STATUS_TRANSITIONS[current]
                or (to == Status.AGED_OUT and row["bucket"] != Bucket.FEED)
                or (current == Status.AGED_OUT and row["bucket"] == Bucket.FEED)
            ):
                raise InvalidStatusTransition(f"Paper {paper_id}: {current} -> {to}")
            now = utc_now()
            conn.execute(
                "UPDATE papers SET status = ?, status_detail = ?, updated_at = ? WHERE id = ?",
                (to, detail, now, paper_id),
            )
