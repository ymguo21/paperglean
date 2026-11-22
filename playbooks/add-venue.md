# Add a conference or journal

1. Resolve the user's request to a supported source and ask for the edition if
   they named a conference without a year. Ask about date range or sample size
   when the request calls for one.

   | User request | Command |
   |---|---|
   | ICLR 2027 | `paperflow ingest venue iclr-2027` |
   | NeurIPS 2025 | `paperflow ingest venue neurips-2025` |
   | ICML 2026 | `paperflow ingest venue icml-2026` |
   | COLT 2026 | `paperflow ingest venue colt-2026` |
   | JMLR | `paperflow ingest journal jmlr` |
   | Nature Machine Intelligence | `paperflow ingest journal natmi` |

   Use `paperflow ingest list` to check what has already been ingested. Append
   `--limit N` to either ingest command for a trial. For a journal, use
   `--since YYYY-MM-DD` to specify the starting date. With no date specified,
   journal ingest follows its recorded progress and uses
   `journals.backfill_years` on the first run.
2. Run the ingest command. Review the number of new papers, the normalized
   decision counts, and the raw label distribution for conferences. A repeat
   ingest can add newly available papers. If a run returns zero, compare with
   `paperflow ingest list` and check whether the source has published the
   edition's accepted papers or any new journal articles.
3. Check the conference labels. By default, accepted OpenReview labels with
   `oral` or `spotlight` map to those tiers, and other accepted labels map to
   `poster`. COLT maps to `untiered`. If an unusual raw label lands in the
   wrong tier, verify what it means in the venue's published results. Add the
   exact label with its intended normalized value under that edition in
   `user/<user_id>/settings.yaml`, preserving existing entries. Create this optional file
   if needed. The following override maps `Featured Presentation` to
   `spotlight` for ICLR 2027.

   ```yaml
   decision_overrides:
     iclr-2027:
       "Featured Presentation": spotlight
   ```

   Rerun the ingest and compare the reported distributions. Report which
   labels were corrected and what the retry confirmed.
4. If ingest fails, run `paperflow check`. For an expired or missing OpenReview
   token, ask the user to run `paperflow openreview-login` in their own
   terminal and enter their two-factor code. Rerun the original ingest after
   they confirm login. For an embedding error, resolve the provider issue and
   check the retry's output before reporting that papers are in the pool.
5. For an unsupported venue the user wants to add, inspect its public metadata
   and identify the authoritative accepted-paper or journal listing. Implement
   a new adapter following
   [`paperflow/sources/base.py`](../paperflow/sources/base.py) and the
   closest existing adapter. Yield normalized records, preserve raw
   decision labels where present, and implement limits and date filtering
   where applicable. Register the source with the appropriate `ingest venue`
   or `ingest journal` command. Add offline fixture tests for record parsing,
   accepted-paper filtering and decision mapping where applicable, limits,
   and a representative failure. Run `uv run pytest` for the new tests before
   trying a small ingest with `--limit N`.

Report the new-paper count and any outstanding source or embedding issues.
Ingest adds papers to the pool for later screening by `paperflow daily`.
