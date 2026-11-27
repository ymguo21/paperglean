"""Queries on the runs table: daily, extra and ingest runs and the progress they record."""

import json
from collections.abc import Mapping
from datetime import date
from typing import Any

from paperglean.store.base import StoreBase
from paperglean.store.encoding import utc_now


class RunQueries(StoreBase):
    """Job runs and their stats."""

    def start_run(self, job: str) -> int:
        row = self.conn.execute(
            "INSERT INTO runs (job, started_at, status) VALUES (?, ?, 'running') RETURNING id",
            (job, utc_now()),
        ).fetchone()
        return row["id"]

    def finish_run(
        self, run_id: int, *, stats: Mapping[str, Any] | None = None, error: str | None = None
    ) -> None:
        result = self.conn.execute(
            """
            UPDATE runs SET finished_at = ?, status = ?, stats_json = ?, error = ?
            WHERE id = ? AND status = 'running'
            """,
            (
                utc_now(), "succeeded" if error is None else "failed",
                json.dumps(dict(stats), ensure_ascii=False) if stats is not None else None,
                error, run_id,
            ),
        )
        if result.rowcount != 1:
            raise ValueError(f"Run {run_id} is missing or already finished")

    def last_successful_run(self, job: str) -> dict[str, Any] | None:
        """The latest finished successful run of a job, with every runs column."""
        row = self.conn.execute(
            """
            SELECT * FROM runs WHERE job = ? AND status = 'succeeded'
            ORDER BY finished_at DESC, id DESC LIMIT 1
            """,
            (job,),
        ).fetchone()
        return dict(row) if row else None

    def daily_completed(self, run_date: date) -> bool:
        """Whether a daily run for this date succeeded."""
        return self.conn.execute(
            """
            SELECT 1 FROM runs WHERE job = 'daily' AND status = 'succeeded'
            AND json_extract(stats_json, '$.run_date') = ? LIMIT 1
            """, (run_date.isoformat(),),
        ).fetchone() is not None

    def runs_of_day(self, run_date: date) -> list[dict[str, Any]]:
        """The daily and extra runs recorded for a run date, oldest first: id, job, status and stats_json."""
        return [dict(row) for row in self.conn.execute(
            """
            SELECT id, job, status, stats_json FROM runs WHERE job IN ('daily', 'extra')
            AND json_extract(stats_json, '$.run_date') = ? ORDER BY id
            """, (run_date.isoformat(),),
        ).fetchall()]

    def running_daily_runs(self) -> list[dict[str, Any]]:
        """Daily and extra runs of any date still marked running, oldest first: id and job."""
        return [dict(row) for row in self.conn.execute(
            "SELECT id, job FROM runs WHERE job IN ('daily', 'extra') AND status = 'running' ORDER BY id"
        )]

    def close_interrupted_run(self, run_id: int, error: str) -> None:
        """Mark a run whose process died as failed, keeping the statistics it last stored."""
        self.conn.execute(
            "UPDATE runs SET finished_at = ?, status = 'failed', error = ? WHERE id = ? AND status = 'running'",
            (utc_now(), error, run_id),
        )

    def set_run_stats(self, run_id: int, stats_json: str) -> None:
        """Replace a run's stored statistics, already encoded as JSON."""
        self.conn.execute("UPDATE runs SET stats_json = ? WHERE id = ?", (stats_json, run_id))

    def daily_runs(self) -> list[dict[str, Any]]:
        """Every daily and extra run, newest first, with every runs column."""
        return [dict(row) for row in self.conn.execute(
            "SELECT * FROM runs WHERE job IN ('daily', 'extra') ORDER BY id DESC"
        )]

    def last_daily_run(self) -> dict[str, Any] | None:
        """The newest daily or extra run: date, job, status, finished_at and stats_json."""
        row = self.conn.execute(
            """
            SELECT COALESCE(json_extract(stats_json, '$.run_date'), substr(started_at, 1, 10)) AS date,
                   job, status, finished_at, stats_json
            FROM runs WHERE job IN ('daily', 'extra') ORDER BY id DESC LIMIT 1
            """
        ).fetchone()
        return dict(row) if row else None

    def feed_completed_on(self, feed_id: str, run_date: date) -> str | None:
        """The run date of the newest run up to `run_date` that completed the feed's collection.

        Runs from before per-feed stats count for the arXiv feed when they completed its collection.
        """
        row = self.conn.execute(
            """
            SELECT json_extract(stats_json, '$.run_date') AS run_date
            FROM runs WHERE job IN ('daily', 'extra') AND run_date <= ?
            AND (
                json_extract(stats_json, ?) = 1
                OR (? AND json_extract(stats_json, '$.feeds') IS NULL AND (
                    json_extract(stats_json, '$.arxiv.completed') = 1
                    OR (status = 'succeeded' AND json_extract(stats_json, '$.arxiv.error') IS NULL)
                ))
            )
            ORDER BY id DESC LIMIT 1
            """, (run_date.isoformat(), f"$.feeds.{feed_id}.completed", feed_id == "arxiv"),
        ).fetchone()
        return row["run_date"] if row else None

    def feed_interrupted_since(self, feed_id: str, run_date: date) -> str | None:
        """The earliest start date that runs up to `run_date` recorded for the feed's collection."""
        return self.conn.execute(
            """
            SELECT MIN(COALESCE(
                json_extract(stats_json, ?),
                CASE WHEN ? AND json_extract(stats_json, '$.feeds') IS NULL
                    THEN json_extract(stats_json, '$.arxiv.since') END
            )) FROM runs
            WHERE job IN ('daily', 'extra') AND json_extract(stats_json, '$.run_date') <= ?
            """, (f"$.feeds.{feed_id}.since", feed_id == "arxiv", run_date.isoformat()),
        ).fetchone()[0]

    def ingest_runs(self) -> list[tuple[str, str]]:
        """(venue id, last successful ingest time) for every ingested venue, by id."""
        return [
            (row["job"].removeprefix("ingest:"), row["last_ingested_at"]) for row in self.conn.execute(
                """
                SELECT job, MAX(finished_at) AS last_ingested_at FROM runs
                WHERE job LIKE 'ingest:%' AND status = 'succeeded' GROUP BY job ORDER BY job
                """
            )
        ]
