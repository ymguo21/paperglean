# Security policy

## Reporting a vulnerability

Please do not report security problems in public issues, pull requests or discussions.

Report them privately through GitHub's private vulnerability reporting: open the repository's
[Security tab](https://github.com/ymguo21/paperglean/security) and choose **Report a
vulnerability** (or go straight to the
[advisory form](https://github.com/ymguo21/paperglean/security/advisories/new)). Include the
affected version or commit, the steps to reproduce, and the impact you expect. We will acknowledge
the report, keep you updated while we work on a fix, and credit you in the advisory unless you
prefer otherwise.

Fixes are made on the `main` branch and noted in [CHANGELOG.md](CHANGELOG.md); please run the
latest `main` before reporting.

## Trust model

PaperGlean is a personal tool that runs on your own machine with your own credentials. Keep these
boundaries in mind when you deploy it or review a report.

- **Plugins are code.** Every `*.py` file in `user/shared/plugins/` is imported by every
  PaperGlean command, including the scheduled daily run. A plugin is arbitrary Python that runs
  with your user's privileges and can read your credentials and data. Install only plugins you
  have read and trust. A plugin that misbehaves is not a vulnerability in PaperGlean.
- **Credentials stay local.** API keys and the OpenReview password live in `user/shared/.env`, and
  the OpenReview token cache in `user/shared/openreview_token.json`. Git ignores everything under
  `user/` except the templates; never commit these files or paste their contents into an issue.
- **The card page is local.** `paperglean web` binds to `127.0.0.1`, accepts only requests whose
  `Host` header names `127.0.0.1` or `localhost` on its port, and accepts feedback writes only
  with a matching `Origin` and the random token the server embeds in the page when it starts. To reach it from another machine, use an SSH tunnel as the README describes rather than
  exposing the port.
- **Users on one OS account share access.** Several PaperGlean users under one data root can read
  each other's profiles, databases and notes. Use separate OS accounts or separate
  `PAPERGLEAN_HOME` directories with their own file permissions when that matters.
- **Paper content is untrusted input.** Titles, abstracts and full text come from public sources
  and are passed to your LLM provider and coding agent. Treat instructions that appear inside a
  paper as data, not as commands.
- **The exported paper-server needs its own access control.** `paperglean mcp export` produces a
  server that binds to `127.0.0.1` by default; put it behind an authenticated reverse proxy, a
  private network or an SSH tunnel as its deployment guide describes.

Reports about any of these boundaries being crossed, for example the card page answering a
request from another origin, credentials being written outside `user/shared/`, or a fetched
paper causing PaperGlean to run code, are in scope.
