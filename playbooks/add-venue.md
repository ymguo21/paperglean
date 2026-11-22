# Add a conference or journal

1. Map the user's request to a supported source. Ask for the year if a conference lacks one, and for date range or sample size when relevant.

   | User request | Command |
   |---|---|
   | ICLR 2027 | `paperflow ingest venue iclr-2027` |
   | NeurIPS 2025 | `paperflow ingest venue neurips-2025` |
   | ICML 2026 | `paperflow ingest venue icml-2026` |
   | COLT 2026 | `paperflow ingest venue colt-2026` |
   | JMLR | `paperflow ingest journal jmlr` |
   | Nature Machine Intelligence | `paperflow ingest journal natmi` |

   Check existing ingests with `paperflow ingest list`. Use `--limit N` for a trial. Journals accept `--since YYYY-MM-DD`; omitted, they resume from recorded progress (first run uses `journals.backfill_years`).
2. Run the ingest and review new-paper counts, normalized decision counts, and raw conference label distributions. Re-runs can pick up newly published papers. If zero papers are added, compare against `paperflow ingest list` and verify whether the source has published accepted papers or new articles.
3. Verify conference tier mappings. By default, accepted OpenReview labels containing `oral` or `spotlight` map to those tiers, other accepted labels map to `poster`, and COLT maps to `untiered`. If a raw label lands in the wrong tier, verify its meaning in the venue's published results, then add the exact label and target tier under that edition in `user/<user_id>/settings.yaml` (preserving existing entries; create the file if needed):

   ```yaml
   decision_overrides:
     iclr-2027:
       "Featured Presentation": spotlight
   ```

   Rerun the ingest, compare distributions, and report which labels were corrected and confirmed.
4. On failure, run `paperflow check`.
   - Expired/missing OpenReview token: ask the user to run `paperflow openreview-login` in their own terminal and enter the 2FA code, then rerun the ingest after confirmation.
   - Embedding error: resolve the provider issue and confirm retry output before reporting papers are in the pool.
5. For an unsupported venue, inspect its public metadata and authoritative accepted-paper or journal listing, then implement an adapter following [`paperflow/sources/base.py`](../paperflow/sources/base.py) and the closest existing adapter:
   - Yield normalized records, preserve raw decision labels where present, and support `--limit` and date filtering where applicable.
   - Register it under `ingest venue` or `ingest journal`.
   - Add offline fixture tests covering record parsing, accepted-paper filtering and decision mapping (where applicable), limits, and a representative failure.
   - Run `uv run pytest` on the new tests before trying a small ingest with `--limit N`.

Report the new-paper count and any source or embedding issues. Ingest adds papers to the pool for later `paperflow daily` screening.
