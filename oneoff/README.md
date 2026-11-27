# One-off data repairs

Schema changes are automatic: PaperGlean migrates a database when it opens it (see
[docs/development/database.md](../docs/development/database.md)). The first upgrade of a database
from before schema versioning already does what these scripts used to do to the schema:

- rebuilds `screenings` with per-venue queue names allowed, the `queue_topic` and
  `selection_json` columns, and the card-number constraint that accepts rejected screenings
  (formerly `fix_screenings_check.py` and the table rebuild in `venue_quotas.py`);
- records the Interest topic in `queue_topic` from `gate_topic_id` for screenings from before
  per-venue queues;
- adds missing `feedback` and `papers` columns and the research-map tables.

If it rebuilds a table, it first copies the database to `paperglean.sqlite3.v0.bak` beside it.

The scripts below repair data or settings, which depend on your configuration and are not
automatic. Each one is safe to run more than once, and each reports only, without writing, until
you pass `--apply`. Run them from the repository root after pulling, once per machine that holds
PaperGlean data:

```sh
uv run python oneoff/venue_quotas.py                   # dry run
uv run python oneoff/venue_quotas.py --apply
uv run python oneoff/clear_extract_failures.py          # dry run
uv run python oneoff/clear_extract_failures.py --apply
uv run python oneoff/migrate_settings.py               # dry run (prints the diff)
uv run python oneoff/migrate_settings.py --apply
uv run paperglean daily
```

Each script processes every user under the data root (`PAPERGLEAN_HOME`, default `user/`).
Add `--user <user_id>` to repair one user.

| Script | Repairs |
|---|---|
| `venue_quotas.py` | Renames the generic queues `interest.journal`, `interest.conference`, `explore.journal`, and `explore.conference` to per-venue queues using the venue registry. Keeps any queue whose venue cannot be inferred. `--apply` upgrades the database schema first. |
| `clear_extract_failures.py` | Clears cached extraction failures, including HTTP 403 errors from anonymous OpenReview PDF downloads, so the next daily run retries those papers. |
| `migrate_settings.py` | Rewrites a `journals:` block in `user/<user_id>/settings.yaml` as `ingest.journal_backfill_years` and `sources.<id>` (the old block is rejected at startup). Keeps `settings.yaml.bak`; YAML comments in a rewritten file are lost. |

`venue_quotas.py` leaves run statistics unchanged. Set `quotas.interest`, `quotas.explore`,
and any topic overrides using the venue IDs in [`user/alice.example/profile.yaml`](../user/alice.example/profile.yaml)
before running `paperglean daily`.

Remove a script once every machine has run it.
