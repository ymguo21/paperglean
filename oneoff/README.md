# One-off data repairs

Scripts that repair existing user databases after a fix. Each one is safe to run more than
once, and each reports only, without writing, until you pass `--apply`. Run them from the
repository root after pulling, once per machine that holds PaperGlean data:

```sh
uv run python oneoff/fix_screenings_check.py            # dry run
uv run python oneoff/fix_screenings_check.py --apply
uv run python oneoff/clear_extract_failures.py          # dry run
uv run python oneoff/clear_extract_failures.py --apply
uv run paperglean daily
```

Each script processes every user under the data root (`PAPERGLEAN_HOME`, default `user/`).
Add `--user <user_id>` to repair one user.

| Script | Repairs |
|---|---|
| `fix_screenings_check.py` | Rebuilds the `screenings` table in older databases. Their card-number constraint also blocked rejected screenings, which aborted every daily run that rejected a paper. |
| `clear_extract_failures.py` | Clears cached extraction failures, including HTTP 403 errors from anonymous OpenReview PDF downloads, so the next daily run retries those papers. |

Remove a script once every machine has run it.
