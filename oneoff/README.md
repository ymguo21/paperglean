# One-off data repairs

Scripts that repair existing user databases or settings after a fix. Each one is safe to run more than
once, and each reports only, without writing, until you pass `--apply`. Run them from the
repository root after pulling, once per machine that holds PaperGlean data:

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
| `venue_quotas.py` | Rebuilds `screenings` for per-venue queues and backfills the selecting topic from `gate_topic_id` for Interest. Preserves `interest.arxiv` and any queue whose venue cannot be inferred. Also repairs the card-number constraint for rejected screenings. |
| `clear_extract_failures.py` | Clears cached extraction failures, including HTTP 403 errors from anonymous OpenReview PDF downloads, so the next daily run retries those papers. |
| `migrate_settings.py` | Rewrites a `journals:` block in `user/<user_id>/settings.yaml` as `ingest.journal_backfill_years` and `sources.<id>` (the old block is rejected at startup). Keeps `settings.yaml.bak`; YAML comments in a rewritten file are lost. |

`venue_quotas.py` leaves run statistics unchanged. Set `quotas.interest`, `quotas.explore`,
and any topic overrides using the venue IDs in [`user/alice.example/profile.yaml`](../user/alice.example/profile.yaml)
before running `paperglean daily`.

Remove a script once every machine has run it.
