# Contributing to PaperGlean

Thank you for helping improve PaperGlean. This guide covers the development setup, the checks a
change must pass, where each kind of contribution belongs, and what a pull request needs.

For a larger change, open an issue first so we can agree on the approach before you write code.
To report a security problem, follow [SECURITY.md](SECURITY.md) instead of opening a public issue.

## Development setup

PaperGlean uses [uv](https://docs.astral.sh/uv/) for its environment and dependencies.

```sh
git clone https://github.com/ymguo21/paperglean.git && cd paperglean
uv sync
```

`uv sync` installs the package with the `dev` dependency group (pytest, respx, ruff and the MCP SDK
used by the paper-server tests). PaperGlean supports Python 3.12 and newer, with no upper limit.
The repository pins Python 3.12 in `.python-version`, so `uv sync` installs it by default: it is the
newest version on which every dependency installs without compiling. On Python 3.13 and later, `uv sync` compiles
`editdistance` (a dependency of `openreview-py` that has no wheels for those versions yet), so a C++
compiler must be installed; to try one, run `uv sync --python 3.14`. CI tests 3.12, 3.13 and 3.14 on
Linux and macOS, and the newest release (3.15) on Linux without blocking a merge. Once
`editdistance` ships newer wheels, the default moves to the newest fully supported version.

PaperGlean runs on Linux and macOS. On Windows, use WSL (see "Platform support" in the
[README](README.md)).

You do not need any API key to develop or test PaperGlean. To try a change end to end, set up a
user as described in the README's quick start; everything under `user/` except the templates is
ignored by Git.

## Tests and lint

Run both before you push; CI runs the same commands.

```sh
uv run python -m pytest -q
uv run ruff check .
```

### Tests never touch the network

The test suite is offline by design, and CI provides no secrets.

- Put recorded responses and sample documents under `tests/fixtures/` (`sources/` for venue and
  paper-source responses, `extract/` for full-text samples, `screen/` and `gate/` for screening
  and gate inputs, `db/` for historical schemas, `daily/` for recorded daily-run statistics), and
  serve them through [respx](https://lundberg.github.io/respx/) or
  `httpx.MockTransport`.
- `tests/conftest.py` gives every test an isolated `PAPERGLEAN_HOME` under a temporary directory,
  clears credential variables, replaces the source pacing clock so no test sleeps, and undoes the
  venues, fetchers, search sources, providers, backends, rubrics, pacing services and plugin loads a
  test registers.
- Optional smoke tests against public endpoints carry `@pytest.mark.live`. They are deselected by
  default (`addopts = -m 'not live'`); run them with `uv run python -m pytest -m live`. They are
  never required to pass in CI.

A bug fix should come with a test that fails without it.

### Lint configuration

Ruff is configured in `pyproject.toml` to codify the style the code already follows: a 120-character
line length and these rule families: `E`, `W`, `F`, `B`, `UP`, `ASYNC`, `BLE`, `EXE`, `FLY`, `G`,
`ISC`, `LOG`, `PGH`, `PIE`, `PLE`, `RUF`, `T10` and `YTT`.

- Mark a deliberate catch-all `except Exception` with `# noqa: BLE001  (reason)`.
- Do not run `ruff format`, and do not re-sort imports or reformat code you are not otherwise
  changing. PaperGlean has no formatter configured; a mass rewrite makes every open pull request
  conflict.

The following are deferred until a dedicated cleanup pull request. Do not fix them as a side
effect of an unrelated change.

| Deferred | Why |
|---|---|
| `E501` line length | About 30 existing lines exceed 120 characters; keep new lines within the limit |
| `I` (import sorting) | Existing imports are not isort-ordered |
| `SIM`, `C4`, `RET`, `PERF` | A handful of existing simplification suggestions each |
| `PL` beyond `PLE`, `TRY`, `ARG` | Mostly style findings (magic values, long functions, unused arguments) |
| `PT` | Pytest style, mostly composite assertions |
| `DTZ`, `S` | Naive dates and Bandit findings need a case-by-case review |
| `B905`, `UP017`, `UP047` | `zip(strict=)`, `datetime.UTC`, PEP 695 generics |
| `RUF021`, `RUF036`, `RUF043`, `RUF059` | Parenthesized `and`/`or`, union order, `match=` patterns, unused unpacked variables |

`RUF001`–`RUF003` (ambiguous Unicode characters) stay off: the en dashes in prompts and the
full-width characters in tests are intentional. A few files carry per-file ignores in
`pyproject.toml`, each with its reason.

## Where contributions go

| Contribution | Where it goes |
|---|---|
| A venue for your own use | A plugin file in `user/shared/plugins/`, which Git does not track. Follow [playbooks/add-venue.md](playbooks/add-venue.md); the API is in [`paperglean/plugin.py`](paperglean/plugin.py) and a full example is [`paperglean/resources/plugins/example_journal.py`](paperglean/resources/plugins/example_journal.py). |
| A full-text fetcher for your own use | A plugin file in `user/shared/plugins/` that registers a fetcher with `@fetcher`. Follow [playbooks/add-fetcher.md](playbooks/add-fetcher.md). |
| A built-in venue | An adapter under `paperglean/sources/`, registered in `paperglean/sources/builtin.py` (or a factory call from `paperglean/sources/families.py` when the venue uses OpenReview, PMLR or Crossref), with recorded responses in `tests/fixtures/sources/` and tests in `tests/test_sources_adapters.py` or `tests/test_venue_registry.py`. Update the venue lists in the README, `AGENTS.md` and `playbooks/add-venue.md`. |
| A built-in full-text fetcher | A `@fetcher` function in `paperglean/papers/fetchers.py` with tests in `tests/test_fetchers.py`. Add it to the default `fulltext.order` in `paperglean/resources/settings.yaml` only if every user should run it, and update the table in `playbooks/add-fetcher.md`. |
| A daily feed, search source, embedding provider, LLM backend or contribution profile for your own use | A plugin file in `user/shared/plugins/`. Each kind has a shipped example under [`paperglean/resources/plugins/`](paperglean/resources/plugins/) and a section in [docs/plugins.md](docs/plugins.md), [docs/embedding-providers.md](docs/embedding-providers.md), [docs/llm-backends.md](docs/llm-backends.md) or [docs/rubrics.md](docs/rubrics.md). |
| A plugin for others to install | A Python package that advertises its module in the `paperglean.plugins` entry-point group, in its own repository. Test it offline with [`paperglean.testing`](paperglean/testing.py). |
| A built-in search source | A `@search_source` function in `paperglean/papers/search_sources.py` (used by `paperglean paper search` and the exported paper-server), with tests in `tests/test_search_sources.py`. |
| A built-in embedding provider or LLM backend | A module under `paperglean/embed/` or `paperglean/llm/` registered like the existing ones. Core ships few on purpose; propose it in an issue first. |
| A change to the plugin API | `paperglean/plugin.py`. Additive changes also update the snapshot in `tests/test_plugin_api.py`; a breaking change raises `API_VERSION` and needs a changelog entry. |
| A database schema change | A new numbered migration and the matching edit to `paperglean/resources/schema.sql`, as [docs/development/database.md](docs/development/database.md) describes. |
| A database query | A method on the mixin for its table in `paperglean/store/` (see "Where queries live" in [docs/development/database.md](docs/development/database.md)). `tests/test_store_boundary.py` rejects SQL anywhere else. |
| A user-tunable setting | Its default goes in `paperglean/resources/settings.yaml`, its validation in the settings section of the area that reads it, as [docs/development/settings.md](docs/development/settings.md) describes; describe it in `playbooks/settings.md`. |
| A change to the daily run | A stage in `paperglean/daily.py`, with pure logic in `paperglean/pipeline/`, following [docs/development/pipeline.md](docs/development/pipeline.md). Re-record `tests/fixtures/daily/` only for an intended change to the stored run statistics. |
| An agent workflow | A playbook in `playbooks/`, linked from the playbook table in `AGENTS.md`. |
| An agent skill | `.claude/skills/<name>/SKILL.md`, with a matching link in `.agents/skills/` so other agents find it. |
| A repair for existing user data | A script in `oneoff/` that reports by default and writes only with `--apply`, listed in `oneoff/README.md`. |

Prefer a plugin over a built-in for a venue or source that few users need. Keep `paperglean/plugin.py`
backward compatible: plugins written against it live outside this repository.

## Commit messages

Write the subject line in the imperative mood and sentence case, without a trailing period, as in
`git log`:

```text
Make venue ingestion and full-text fetching pluggable
Download OpenReview PDFs via the API, keep logins alive, and pace all sources
```

Keep the subject under about 72 characters. Use the body, after a blank line, to explain why the
change is needed when the subject alone does not.

## Pull requests

Before you open a pull request, check that:

- [ ] `uv run python -m pytest -q` and `uv run ruff check .` pass.
- [ ] New behaviour has offline tests; nothing in the default test run touches the network.
- [ ] `uv.lock` is updated (`uv lock`) if `pyproject.toml` changed, and no runtime dependency was
      added without discussion.
- [ ] User-facing changes are reflected in the README, `AGENTS.md` (CLI and paths tables) and the
      affected playbooks.
- [ ] `CHANGELOG.md` has an entry under "Unreleased" for any user-visible change.
- [ ] No credentials, personal data or files from `user/` (other than the tracked templates) are
      included.
- [ ] The change does not reformat or re-sort code it does not otherwise touch.

### After you open a pull request

1. CI runs lint and the tests on Linux and macOS. A first-time contributor's run waits until the
   maintainer starts it.
2. The maintainer's coding agent reviews the change against the checklist in
   [docs/development/reviewing.md](docs/development/reviewing.md) and leaves comments. You can ask
   your own agent to run the same review before you open the pull request.
3. The maintainer reads the change and the review, then approves it or asks for changes. Reply to
   each comment, push fixes as new commits (no force-push needed), and resolve the conversations.
4. An approved pull request is squash-merged into `main`, so its commits become one commit whose
   message follows the rules above.

By contributing, you agree that your contribution is licensed under the project's
[MIT License](LICENSE).
