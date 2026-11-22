# Set up PaperFlow

1. Work from the repository root. Check that `uv` is available and run `uv sync`
   to provision the project's Python 3.12 environment. If this fails, resolve the
   reported Python or dependency issue before moving on. Use `uv run paperflow`
   for the CLI commands below when the project environment is inactive.
2. Ask the user to fill in `user/shared/.env` locally using the
   [README](../README.md#quick-start). If the file is missing, have them run
   `cp user/shared/.env.example user/shared/.env`. When `PAPERFLOW_HOME` is set,
   create its `shared/` directory if needed and copy `user/shared/.env.example`
   to `$PAPERFLOW_HOME/shared/.env`.
   For the daily run, confirm they have configured the LLM and embedding
   providers. Ask whether they want OpenReview conference ingest now.
3. Run `paperflow user list`. Identify the user's ID and run
   `paperflow user add <user_id>` if it has no directory. Tell the user their
   assigned web port. Pass `--user <user_id>` before each user-specific
   subcommand for the rest of setup.
4. For OpenReview, have the user set `OPENREVIEW_USERNAME` and
   `OPENREVIEW_PASSWORD`, then run `paperflow openreview-login` in their own
   terminal and enter their two-factor code there. Ask whether the terminal
   reported success. If login fails, run `paperflow check`, then ask the user
   to correct the indicated credentials or retry the interactive login.
5. Run `paperflow check`. Review the LLM and embedding endpoint results, profile
   and seed validation, OpenReview credential status, and scheduler
   registration. If a provider check fails, give the user the variable names and
   the issue to resolve, such as bad credentials, an unreachable endpoint, or
   an unavailable model. Rerun `paperflow check` after the correction. On a
   fresh clone, a missing profile and unregistered schedule identify the
   remaining setup steps. An unregistered schedule is a warning. Treat
   OpenReview login as a prerequisite for OpenReview ingestion and continue
   onboarding if the user defers it.
6. Follow [Create a profile](create-profile.md) to finish onboarding. If the user
   already has a profile, validate it and reuse it unless they ask for changes.
   With a valid profile, proceed to the first-run, card-review, and scheduling
   steps in that playbook.

