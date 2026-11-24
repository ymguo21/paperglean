# Set up PaperGlean

1. From the repo root, verify `uv` is available and run `uv sync` to provision the Python 3.12 environment. Resolve any Python or dependency errors before continuing. Run commands with `uv run paperglean` when the environment is inactive.
2. Ask the user to fill in `user/shared/.env` locally using [README](../README.md#quick-start). If missing, have them run `cp user/shared/.env.example user/shared/.env` (or, when `PAPERGLEAN_HOME` is set, create `$PAPERGLEAN_HOME/shared/` if needed and copy `user/shared/.env.example` to `$PAPERGLEAN_HOME/shared/.env`). Confirm LLM and embedding providers are configured for the daily run, and ask if they want to set up OpenReview access.
3. Run `paperglean user list`. Identify the user's ID, run `paperglean user add <user_id>` if they have no directory, and tell them their assigned web port. Pass `--user <user_id>` before each user-specific subcommand for the rest of setup.
4. If they want OpenReview ingest or PDF downloads, have them set `OPENREVIEW_USERNAME` and `OPENREVIEW_PASSWORD`, run `paperglean openreview-login` in their own terminal, and enter the 2FA code. Ask whether login succeeded. If it failed, run `paperglean check` and ask them to fix the indicated credentials or retry login.
5. Run `paperglean check` and review LLM/embedding endpoints, profile and seed validation, OpenReview status, and scheduler registration.
   - If a provider check fails, report the variable names and issue (bad credentials, unreachable endpoint, or unavailable model), then rerun `paperglean check` after the fix.
   - On a fresh clone, a missing profile and unregistered schedule (a warning) show the remaining steps.
   - OpenReview ingest and PDF downloads require login. If login is pending, `check` warns and onboarding continues.
   - PaperGlean refreshes the OpenReview access token automatically. Use the expiry and sign-in guidance from `check` to tell when another interactive login is needed.
6. Finish onboarding via [Create a profile](create-profile.md). If a profile already exists, validate and reuse it unless the user wants edits, then proceed to its first-run, card-review, and scheduling steps.
