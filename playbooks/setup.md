# Set up PaperFlow

1. From the repo root, verify `uv` is available and run `uv sync` to provision the Python 3.12 environment. Resolve any Python or dependency errors before continuing. Run commands with `uv run paperflow` when the environment is inactive.
2. Ask the user to fill in `user/shared/.env` locally using [README](../README.md#quick-start). If missing, have them run `cp user/shared/.env.example user/shared/.env` (or, when `PAPERFLOW_HOME` is set, create `$PAPERFLOW_HOME/shared/` if needed and copy `user/shared/.env.example` to `$PAPERFLOW_HOME/shared/.env`). Confirm LLM and embedding providers are configured for the daily run, and ask if they want OpenReview conference ingest now.
3. Run `paperflow user list`. Identify the user's ID, run `paperflow user add <user_id>` if they have no directory, and tell them their assigned web port. Pass `--user <user_id>` before each user-specific subcommand for the rest of setup.
4. If they want OpenReview ingest, have them set `OPENREVIEW_USERNAME` and `OPENREVIEW_PASSWORD`, run `paperflow openreview-login` in their own terminal, and enter the 2FA code. Ask whether login succeeded. If it failed, run `paperflow check` and ask them to fix the indicated credentials or retry login.
5. Run `paperflow check` and review LLM/embedding endpoints, profile and seed validation, OpenReview status, and scheduler registration.
   - If a provider check fails, report the variable names and issue (bad credentials, unreachable endpoint, or unavailable model), then rerun `paperflow check` after the fix.
   - On a fresh clone, a missing profile and unregistered schedule (a warning) show the remaining steps.
   - OpenReview login is only needed for OpenReview ingest; without it, `check` warns and onboarding continues.
6. Finish onboarding via [Create a profile](create-profile.md). If a profile already exists, validate and reuse it unless the user wants edits, then proceed to its first-run, card-review, and scheduling steps.
