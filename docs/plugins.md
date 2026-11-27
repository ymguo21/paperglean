# Writing PaperGlean plugins

A plugin is a Python module that registers **venues** (conferences and journals PaperGlean can ingest) or **full-text fetchers** (places to find a paper's PDF or text) when it is imported.
Everything a plugin may use is in [`paperglean.plugin`](../paperglean/plugin.py); its docstring is the API reference.

## Trust model

A plugin is ordinary Python. PaperGlean imports it with your user account's privileges, before anything else runs, and it can read your files, your `.env` credentials and the database.
Install or copy only plugins whose code you have read or whose authors you trust, as you would any other Python package.
Declaring credentials with `env=` (below) exposes them to a plugin through `ctx.env`, which is the supported way to read them; it is not a sandbox.

## Pick the lightest kind

| You want to | Write |
|---|---|
| Add a conference on OpenReview, a conference in PMLR, or a journal with abstracts in Crossref | One family factory call: `openreview_venue`, `pmlr_venue` or `crossref_journal` |
| Add any other conference or journal | A venue plugin: `@journal` or `@conference` |
| Find PDFs or text in another place | A fetcher plugin: `@fetcher` |

A family factory needs two lines:

```python
from paperglean.plugin import openreview_venue, register

register(openreview_venue("colm", "COLM", venue_id="colmweb.org/{year}/Conference"))
```

A venue plugin yields `Record`s; PaperGlean fills in the source, bucket and venue name, drops records before `ctx.since`, stops at `ctx.limit` and applies `decision_overrides`.
Start from [`example_journal.py`](../paperglean/resources/plugins/example_journal.py) (an RSS journal with a validated `sources.<id>` option).
A conference is a class with `editions(ctx)` (years with accepted papers) and `fetch(ctx)` (papers of `ctx.year`).

A fetcher returns PDF bytes, a text-only `Document`, or `None` to step aside, and raises `ExtractionError` when its source will never have the paper or `TransientPDFError` when a later day may succeed.
Start from [`example_fetcher.py`](../paperglean/resources/plugins/example_fetcher.py). A fetcher runs only when the user lists its name in `fulltext.order`.

Rules for every plugin:

- Ids and names are permanent: venue ids and fetcher names use lowercase letters, digits and `_`, and stored papers are matched by venue name.
- Make HTTP requests through `ctx.client` (or `ctx.download` in a fetcher) and list every host in `hosts={"host": seconds}` with the minimum interval between requests. PaperGlean paces each host across processes.
- Never print, log or put credentials or other `ctx.env` values in error messages.

## LLM backends and screening rubrics

An **LLM backend** makes PaperGlean's structured calls (screening, cluster names, the `check` test) over another provider protocol. Register a factory with `@llm_backend("name", options=..., needs_api_key=..., env=...)`; its client's `complete(request)` returns `LLMResult(output, usage)`, raises `LLMError(transient=True)` for outages and `LLMOutputError` for an unusable reply. Users select it with `llm.backend`.
Start from [`example_llm_backend.py`](../paperglean/resources/plugins/example_llm_backend.py) (OpenAI-compatible Chat Completions) and read [LLM backends](llm-backends.md).

A **contribution profile** adds a field's contribution types and scoring guidance to an existing rubric without copying its prompt: `register_profile(ContributionProfile(id=..., rubric="ml", choice=..., calibration=..., types=(ContributionType(...), ...)))`. A **rubric** (`register_rubric(Rubric(...))`) replaces the whole instruction template and output schema. Users enable them under `screening` (`rubric`, `profiles`).
[`ai4science.py`](../paperglean/resources/plugins/ai4science.py) is a complete profile; read [Screening rubrics](rubrics.md), including which output fields a rubric's schema must keep.

Backend names, rubric names and profile ids use lowercase letters, digits and `_`. Profile ids are stored with every screening, so they are permanent.

## Credentials

A plugin that needs its own API key declares the variable names with `env=`:

```python
@fetcher("core_pdf", hosts={"api.core.example": 1.0}, env=("CORE_API_KEY",))
def core_pdf(ctx):
    key = ctx.env.get("CORE_API_KEY")
    if not key:
        return None          # step aside until the user sets the key
    ...
```

`env=` works the same on `@journal`, `@conference`, `@llm_backend` and `VenueSpec(..., env=(...))`. The family factories take no `env=`, because their sources read no keys.
Names use uppercase letters, digits and `_`; a single string counts as one name.

How a value reaches the plugin:

1. PaperGlean imports plugins, collecting every declared name.
2. Loading settings reads each declared name, along with PaperGlean's own keys, from the process environment, or else from `user/shared/.env`. The process environment wins.
3. Ingest passes these values as `IngestContext.env`, and the full-text chain as `FetchContext.env`. A variable that is unset is missing from `ctx.env`, so use `ctx.env.get(...)`.

`paperglean check` warns (it does not fail) about every declared variable that is unset, naming the plugin and the variable, and never prints values.
Users add the key to `user/shared/.env` themselves; agents never read or edit that file.

In paper-server, the same declaration makes `load_env` read the name from the server's environment or `.env`, and `paper-server check` reports which declared keys are set.

## Testing plugins offline

[`paperglean.testing`](../paperglean/testing.py) runs a plugin with canned HTTP responses: no network, no pacing sleeps, and no registrations leaking between tests. It needs neither pytest nor respx, so it works with any test runner.

```python
from datetime import date

import pytest
from paperglean.plugin import ExtractionError
from paperglean.testing import plugin_scope, run_fetcher, run_venue, source_record

FEED = open("tests/feed.xml").read()


@pytest.fixture
def scope():
    with plugin_scope() as scope:          # everything registered inside is removed afterwards
        yield scope


def test_journal(scope):
    scope.load("src/my_plugins/journal.py")   # or a module name: scope.load("my_plugins.journal")
    run = run_venue("my_journal", http={"https://journal.example.org/rss.xml": FEED},
                    since=date(2026, 1, 1), options={"feed_url": "https://journal.example.org/rss.xml"},
                    today=date(2026, 11, 27))
    assert [record.title for record in run.records] == ["Feed paper"]
    assert run.stats == {"skipped_no_abstract": 1}


def test_fetcher(scope):
    scope.load("my_plugins.fetcher")
    paper = source_record(doi="10.1234/x")
    run = run_fetcher("core_pdf", paper, env={"CORE_API_KEY": "fake"}, http={
        "https://api.core.example/works": {"pdf": "https://files.core.example/1.pdf"},
        "https://files.core.example/1.pdf": b"%PDF-1.4 ...",
    })
    assert run.result.startswith(b"%PDF")
    assert run.requests[0].headers["Authorization"] == "Bearer fake"
    with pytest.raises(ExtractionError):
        run_fetcher("core_pdf", source_record(), env={"CORE_API_KEY": "fake"})
```

- `run_venue(id, http=..., year=, since=, limit=, options=, env=, decision_overrides=, today=)` validates `options` like settings do, runs a conference's `editions` and picks `year` (default: the newest) within the supported window, and returns `records`, `stats` (the `ctx.count` counters), `year`, `editions` and `requests`.
- `run_fetcher(name, record, http=..., env=)` returns `result` and `requests`; errors such as `ExtractionError` are raised unchanged.
- `http` is a mapping from URL to a response, a handler `(httpx.Request) -> response`, or a `MockHTTP`. A key may start with a method (`"POST https://..."`); a key without a query string matches any query string. A response is a string, bytes, a dict or list (JSON), a status code, an `httpx.Response` or a handler. A request that nothing matches raises `UnexpectedRequest` and names the URL.
- `scope.load` raises the plugin's own exception, unlike PaperGlean's loader, which reports the error and skips the plugin.

## Package and publish a plugin

Any distribution can advertise plugin modules in the `paperglean.plugins` entry-point group. PaperGlean imports each module, which registers its venues or fetchers on import, exactly like a file in the plugin directory.

```text
paperglean-colm/
├── pyproject.toml
├── src/paperglean_colm/__init__.py
├── src/paperglean_colm/venues.py
└── tests/test_venues.py
```

```toml
[project]
name = "paperglean-colm"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = []          # third-party libraries your plugin imports; see the note below

[project.entry-points."paperglean.plugins"]
colm = "paperglean_colm.venues"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

The entry point's value is a module path. A `module:attribute` value is accepted, and the attribute must exist, but PaperGlean only imports the module.
Do not list `paperglean` in `dependencies`: the plugin runs inside a PaperGlean checkout that already provides it, and installing a different `paperglean` from an index would replace it.

Install a plugin into PaperGlean's environment from the PaperGlean checkout:

```sh
uv pip install paperglean-colm                    # from an index
uv pip install /path/to/paperglean-colm           # from a local directory or wheel
uv pip install -e /path/to/paperglean-colm        # while developing it
uv run paperglean check                           # lists the plugin, its origin and what it registered
```

`uv run` keeps packages that `uv.lock` does not list, but a plain `uv sync` removes them: after `uv sync`, run `uv pip install` again, or sync with `uv sync --inexact`.
Remove a plugin with `uv pip uninstall paperglean-colm`.

For paper-server (exported with `paperglean mcp export`), fetchers import from `paper_server.fetchers` instead of `paperglean.plugin`, and the entry-point group is `paper_server.plugins`. Ship a separate module for each group if one package supports both.

## Load order and origins

Every PaperGlean command that reads settings, and the local card server, loads plugins before it reads settings or profiles:

1. built-in venues and fetchers;
2. `*.py` files in `<PAPERGLEAN_HOME>/shared/plugins/` (default `user/shared/plugins/`), in file-name order, skipping names that start with `_`;
3. entry points in the `paperglean.plugins` group, sorted by distribution name and then entry-point name.

The first plugin to register an id keeps it. A later plugin that registers the same venue id, venue name or fetcher name fails to load, and the error names the plugin that registered it first: a file path, or the distribution, version and entry point.
A plugin that raises during import is reported and skipped. Anything it registered before the error is removed, and the other plugins still load.
`paperglean check` prints one line per plugin: `PASS` with what it registered, `FAIL` with the import error, and `WARN` for each declared variable that is unset.

## API stability

`paperglean.plugin.API_VERSION` is `1`. Within one version, changes are additive only: new exports, new optional keyword arguments, and new fields with defaults on `Record`, `VenueSpec`, `IngestContext`, `FetchContext` and `Document`.
Anything else, such as a removed or renamed name, parameter or field, raises `API_VERSION`, and the changelog explains how to migrate.
`tests/test_plugin_api.py` freezes this surface, so an accidental break fails PaperGlean's own test suite.
A plugin that needs a newer feature can check it at import time, for example `if not hasattr(paperglean.plugin, "name"): raise ImportError("needs a newer PaperGlean")`, and PaperGlean will report that message.
