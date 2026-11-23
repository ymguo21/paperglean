"""One-off: clear cached screening extraction failures so the next daily run retries them.

Run from the repository root after updating to the shared full-text fetching:

    uv run python oneoff/clear_extract_failures.py             # report what would change
    uv run python oneoff/clear_extract_failures.py --apply     # delete failures, reset papers

Add `--user <user_id>` to limit the run to one user. Without it, every user under the data
root (`PAPERGLEAN_HOME`, default `user/`) that has a database is processed. Successful
extractions, screenings, and cards are never touched.
"""

import argparse
import sqlite3
from contextlib import closing

from paperglean.paths import UserPaths, paperglean_home, user_ids, validate_user_id
from paperglean.store.db import utc_now


def _counts(conn: sqlite3.Connection) -> tuple[int, int]:
    rows = conn.execute("SELECT COUNT(*) FROM extractions WHERE error IS NOT NULL").fetchone()[0]
    papers = conn.execute("SELECT COUNT(*) FROM papers WHERE status = 'extract_failed'").fetchone()[0]
    return rows, papers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--user", help="Only process this user ID")
    parser.add_argument("--apply", action="store_true", help="Write the changes (default: report only)")
    args = parser.parse_args()

    home = paperglean_home()
    if args.user:
        validate_user_id(args.user)
        selected = [args.user]
    else:
        selected = user_ids(home)
    databases = [(user, UserPaths(home, user).db) for user in selected]
    databases = [(user, path) for user, path in databases if path.is_file()]
    if not databases:
        print(f"No user databases found under {home}")
        return 1

    for user, path in databases:
        with closing(sqlite3.connect(path, timeout=60, isolation_level=None)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                rows, papers = _counts(conn)
                if args.apply:
                    conn.execute(
                        "UPDATE papers SET status = 'embedded', status_detail = NULL, updated_at = ? "
                        "WHERE status = 'extract_failed'",
                        (utc_now(),),
                    )
                    conn.execute("DELETE FROM extractions WHERE error IS NOT NULL")
                    left = _counts(conn)
                    conn.execute("COMMIT")
                else:
                    conn.execute("ROLLBACK")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        if args.apply:
            print(f"{user}: deleted {rows} failed extractions, reset {papers} papers to embedded "
                  f"(remaining: {left[0]} failures, {left[1]} extract_failed papers)")
        else:
            print(f"{user}: {rows} failed extractions, {papers} extract_failed papers (dry run; pass --apply)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
