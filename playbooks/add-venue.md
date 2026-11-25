# Add a conference or journal

1. Map the user's request to a supported source. Each conference supports its latest five editions: for ICLR, ICML, and NeurIPS, the newest year with accepted papers on OpenReview and the four years before it (earlier editions may not be on OpenReview); for COLT, the newest PMLR volume and the four before it. `--year` picks the edition; omitted, the newest. Ask for date range or sample size when relevant.

   | User request | Command |
   |---|---|
   | ICLR 2026 | `paperglean ingest venue iclr --year 2026` |
   | NeurIPS 2025 | `paperglean ingest venue neurips --year 2025` |
   | ICML (newest) | `paperglean ingest venue icml` |
   | COLT 2026 | `paperglean ingest venue colt --year 2026` |
   | JMLR | `paperglean ingest journal jmlr` |
   | Nature Machine Intelligence | `paperglean ingest journal natmi` |

   For several years, run one command per year. If a year is outside the supported range, the command names the range; report it. Check existing ingests with `paperglean ingest list`. Use `--limit N` for a trial. Journals accept `--since YYYY-MM-DD`; omitted, they resume from recorded progress (first run uses `journals.backfill_years`).
2. Run the ingest and review new-paper counts, normalized decision counts, and raw conference label distributions. Re-runs can pick up newly published papers. If zero papers are added, compare against `paperglean ingest list` and verify whether the source has published accepted papers or new articles.
3. Verify conference tier mappings. By default, accepted OpenReview labels containing `oral` or `spotlight` map to those tiers, other accepted labels map to `poster`, and COLT maps to `untiered`. If a raw label lands in the wrong tier, verify its meaning in the venue's published results, then propose adding the exact label and target tier under that edition in `user/<user_id>/settings.yaml` (preserving existing entries; create the file if needed). Show the diff and get confirmation before writing:

   ```yaml
   decision_overrides:
     iclr-2027:
       "Featured Presentation": spotlight
   ```

   Rerun the ingest, compare distributions, and report which labels were corrected and confirmed.
4. On failure, run `paperglean check`.
   - PaperGlean can renew an expired OpenReview access token with a valid cached refresh token. If `check` asks for a new login, have the user run `paperglean openreview-login` in their own terminal and enter the 2FA code, then rerun the ingest after confirmation.
   - Embedding error: resolve the provider issue and confirm retry output before reporting papers are in the pool.
5. For an unsupported venue, inspect its public metadata and authoritative accepted-paper or journal listing, then implement an adapter following [`paperglean/sources/base.py`](../paperglean/sources/base.py) and the closest existing adapter:
   - Yield normalized records, preserve raw decision labels where present, and support `--limit` and date filtering where applicable.
   - Register its ID, bucket, display name, and source in [`paperglean/venues.py`](../paperglean/venues.py). Wire the adapter into [`paperglean/sources/ingest.py`](../paperglean/sources/ingest.py), including edition discovery for conferences if the source needs it.
   - Add offline fixture tests covering record parsing, accepted-paper filtering and decision mapping (where applicable), limits, and a representative failure.
   - Run `uv run pytest` on the new tests before trying a small ingest with `--limit N`.

Report the new-paper count and any source or embedding issues. Ingest adds papers to the pool for later `paperglean daily` screening.
Ask whether to add the venue to `quotas.explore`, to the `quotas.interest` defaults, or to specific topics' `quota` mappings. If a topic inherits defaults and needs its own mapping, include every venue that should have a positive quota for that topic. Show the proposed profile diff and get confirmation before writing.
