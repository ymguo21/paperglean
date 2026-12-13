# Writing PaperGlean plugins

A plugin is a Python module that registers extensions when it is imported: **venues** (conferences and journals PaperGlean can ingest, and **feeds** of new papers that every daily run collects), **full-text fetchers** (places to find a paper's PDF or text), **search sources** (indexes `paperglean paper search` can query), **embedding providers**, **LLM backends**, and screening **rubrics** or **contribution profiles**.
Everything a plugin may use is in [`paperglean.plugin`](../paperglean/plugin.py); its docstring is the API reference.

## Trust model

A plugin is ordinary Python. PaperGlean imports it with your user account's privileges, before anything else runs, and it can read your files, your `.env` credentials and the database.
Install or copy only plugins whose code you have read or whose authors you trust, as you would any other Python package.
Declaring credentials with `env=` (below) exposes them to a plugin through `ctx.env`, which is the supported way to read them; it is not a sandbox.

## Pick the lightest kind

| You want to | Write |
|---|---|
| Add a conference on OpenReview, a conference in PMLR, a journal with abstracts in Crossref, or a journal indexed in PubMed | One family factory call: `openreview_venue`, `pmlr_venue`, `crossref_journal` or `pubmed_journal` |
| Add any other conference or journal | A venue plugin: `@journal` or `@conference` |
| Add a source of new papers to collect every day, like arXiv | A feed plugin: `@feed` |
| Find PDFs or text in another place | A fetcher plugin: `@fetcher` |
| Search another index by keywords | A search source plugin: `@search_source` |
| Use another embedding service or a local model | An embedding provider: `@embedding_provider` ([Embedding providers](embedding-providers.md)) |
| Use an LLM provider with another protocol | An LLM backend: `@llm_backend` ([LLM backends](llm-backends.md)) |
| Score papers of another field | A contribution profile or rubric: `register_profile`, `register_rubric` ([Screening rubrics](rubrics.md)) |

A family factory needs two lines:

```python
from paperglean.plugin import openreview_venue, register

register(openreview_venue("colm", "COLM", venue_id="colmweb.org/{year}/Conference"))
```

`pubmed_journal(id, name, abbreviation, *, pdf_url=None, query=None)` lists a journal indexed in PubMed by its title abbreviation (`"Mol Syst Biol"`), research articles only, dated by the day PubMed entered each record. `pdf_url` is a template for openly available publisher PDFs (`{doi}`, `{doi_suffix}`), and `query` a PubMed search expression ANDed to the listing, which readers can replace under `sources.<id>.query`; `sources.<id>.dropped_types` lists the publication types it skips. Its records carry `pmid`, `pmcid` and, when PubMed names the preprint the article updates, `preprint_doi`.

A venue plugin yields `Record`s; PaperGlean fills in the source, bucket and venue name, drops records before `ctx.since`, stops at `ctx.limit` and applies `decision_overrides`.
Start from [`example_journal.py`](../paperglean/resources/plugins/example_journal.py) (an RSS journal with a validated `sources.<id>` option).
A conference is a class with `editions(ctx)` (years with accepted papers) and `fetch(ctx)` (papers of `ctx.year`).

### Full-text routes

Every venue and feed states the full-text route its papers are read through, so screening knows where to look:

- `route="ml"`: arXiv first, then the venue's PDF, OpenReview and open-access copies (`fulltext.ml`). For arXiv and OpenReview papers and ML conferences and journals.
- `route="ai4bio"`: PubMed Central and the publisher's PDF first, preprints after (`fulltext.ai4bio`). For journal articles with a DOI, PubMed or PMC records, and bioRxiv. A paper on this route that no source has yet, published fewer than `fulltext.retry_days` days ago, is tried again on a later day.

`@journal`, `@conference`, `@feed`, `VenueSpec` and `crossref_journal` take `route` without a default, because a plugin's field is not something PaperGlean can guess, and registering a venue without one fails with a message naming both routes. The families tied to one field set it for you: `openreview_venue` and `pmlr_venue` are on `ml`, `pubmed_journal` on `ai4bio`; each accepts `route=` to override. A record's identifiers (`doi`, `pmid`, `pmcid`, `preprint_doi`, `arxiv_id`) are what the route's fetchers look papers up by, so fill in every one the source gives.

## Feeds

A feed is a venue that every daily run collects for each reader who lists it in `feeds` in their `profile.yaml`, as it collects arXiv; arXiv itself is the built-in feed `arxiv`, registered through the same API, and so is `biorxiv` (first versions of new bioRxiv preprints in the categories `sources.biorxiv.categories` names).

**bioRxiv is not ready for daily use.** No default, template or example lists `biorxiv`. Its listings come from bioRxiv's public API, but full text for its preprints comes only from bioRxiv's requester-pays S3 bucket, which needs the reader's own `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in `user/shared/.env` (billed to their AWS account), and that bucket's layout is not verified yet (`MecaIndex` in `paperglean/papers/biorxiv.py`). Without the keys, such a preprint is read only when another source on the `ai4bio` route (PubMed Central for its journal version, the publisher, arXiv, OpenAlex or Semantic Scholar) has a copy; otherwise it is never screened.
Use one for another preprint server, a stream of new submissions or a curated daily list. For a source you read once in a while, write a journal instead.

```python
from datetime import date
from paperglean.plugin import Record, feed

@feed("my_preprints", name="My Preprints", route="ml", hosts={"api.preprints.example": 1.0})
def fetch(ctx):
    listing = ctx.client.get("https://api.preprints.example/new",
                             params={"from": ctx.since.isoformat(), "to": ctx.today.isoformat()})
    for item in listing.json():
        yield Record(title=item["title"], abstract=item["abstract"], url=item["url"],
                     paper_date=date.fromisoformat(item["posted"]), pdf_url=item.get("pdf"))
```

- `fetch(ctx)` yields the papers published from `ctx.since` to `ctx.today`. `ctx.since` is the day after the feed's last completed daily collection, within the recency window, so a feed that failed or missed days catches up; a feed's first run starts yesterday, or on Thursday when yesterday was Friday to Sunday, as arXiv's does. PaperGlean drops records outside that range.
- A reader receives exactly the feeds their profile lists; there is no default. A feed's options go under `sources.<id>` in settings, as for any venue:

  ```yaml
  # user/<user_id>/profile.yaml
  feeds: [arxiv, my_preprints]       # [] collects no feed
  arxiv_categories: [cs.LG, stat.ML]  # required with arxiv; q-bio.GN, q-bio.QM, q-bio.BM and others too

  # user/<user_id>/settings.yaml
  sources:
    my_preprints: {subjects: [genomics]}
  ```

  arXiv's categories stay in `arxiv_categories` in `profile.yaml`; `sources.arxiv` is rejected, and so is `feeds` in `settings.yaml`. A topic that counts a feed in its `interest` that `feeds` does not list fails to load.
- Feed papers follow arXiv's rules: they stay eligible for `arxiv_window_days` after publication and then age out, they fill a topic's Interest count of their own (`interest.<id>` in a topic of the profile; never joined with `+` into a venue set), and a later journal or conference record of the same paper takes it over. Feeds have no Explore queue: Explore orders papers by an editorial signal (journal acceptance or a conference tier) that a feed does not have, so `quotas.explore.<feed id>` is rejected.
- Papers are matched by normalized title, by an equal DOI, arXiv ID, OpenReview ID or PMID, and by a preprint link (a record's `preprint_doi`, or a bioRxiv record that carries its journal DOI); fill every identifier the source gives. When two feeds yield the same paper, the feed that stored it first keeps it (and its Interest queue); the other only fills identifiers the paper lacks, such as `arxiv_id` or `doi`. When the rules point at two different stored papers, the record joins the one its DOI (else arXiv ID, OpenReview ID, PMID, preprint link, title) names, the other is left alone, and ingest counts `match_conflicts` ([database.md](development/database.md#matching-the-same-paper)).
- A feed that raises is reported under its id in the run's `feeds` statistics and in `paperglean status`; the other feeds and the run go on, and the next run retries from the same `since`.
- Try a feed with `paperglean ingest <id> --dry-run`, then `--since YYYY-MM-DD --limit N` for a trial or a backfill. This adds papers to the pool but leaves the daily run's progress alone.
- In the database every feed's papers have bucket `arxiv` (`Bucket.FEED` is the same value as `Bucket.ARXIV`): arXiv was the only feed when that column was defined, and keeping the value spared rewriting every stored paper. arXiv's papers have no `venue`; other feeds' papers store the feed's name there.

Start from [`example_feed.py`](../paperglean/resources/plugins/example_feed.py) (a paged JSON listing with options), and test it with `run_feed` below.

A fetcher returns PDF bytes, a text-only `Document`, or `None` to step aside, and raises `ExtractionError` when its source will never have the paper or `TransientPDFError` when a later day may succeed.
Start from [`example_fetcher.py`](../paperglean/resources/plugins/example_fetcher.py). A fetcher runs only on a route whose list names it: `fulltext.ml` or `fulltext.ai4bio` (paper-server: `PAPER_FETCH_ORDER_ML`, `PAPER_FETCH_ORDER_AI4BIO`). Give it a short `description=` such as "the library's PDF": paper-server's `fetch` tool lists the configured routes by these descriptions (default: the name). `version="published"` or `"preprint"` says which version of a paper its source holds; `meta.json` reports it as `text_version` (a `Document` may set its own `version`). `ctx.route` names the route the chain runs and `ctx.figures` whether the caller wants figure pages. A fetcher that lacks the identifier it needs raises `ExtractionError` at once, without a request.

A search source returns `SourceRecord`s for the keywords, most relevant first; see [Search sources](#search-sources).

Rules for every plugin:

- Ids and names are permanent: venue ids, fetcher names and search source names use lowercase letters, digits and `_`, and stored papers are matched by venue name.
- Make HTTP requests through `ctx.client` (or `ctx.download` in a fetcher) and list every host in `hosts={"host": seconds}` with the minimum interval between requests. PaperGlean paces each host across processes.
- Never print, log or put credentials or other `ctx.env` values in error messages.

## Search sources

A search source adds an index to `paperglean paper search <name>` and to paper-server's `search` tool. Like a fetcher, it is offered only when the user lists its name in `search.sources` (paper-server: `PAPER_SEARCH_SOURCES`); the first listed source is the default. Once listed, it appears in the MCP tool's `source` choices and in the server's instructions, and `paperglean check` shows the list. The built-in sources are `s2`, `arxiv`, `openreview`, `openalex` and `pubmed`.

```python
from paperglean.plugin import SearchContext, search_source


@search_source("europepmc", description="Europe PMC (life sciences)", hosts={"www.ebi.ac.uk": 0.5})
def europepmc(ctx: SearchContext):
    response = ctx.client.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search", params={
        "query": ctx.keywords, "pageSize": ctx.max_results, "resultType": "core", "format": "json",
    })
    for item in response.raise_for_status().json()["resultList"]["result"]:
        yield ctx.record(title=item["title"], url=f"https://europepmc.org/article/{item['source']}/{item['id']}",
                         source_id=item["id"], doi=item.get("doi"),
                         abstract=item.get("abstractText", ""),
                         venue_year=int(item["pubYear"]) if item.get("pubYear") else None)
```

- `ctx.keywords` holds the user's plain keywords; translate them into the index's query syntax.
- Return or yield the index's best hits, most relevant first. PaperGlean reads at most `ctx.max_results` (100) of them, drops papers published before `ctx.since`, adds Semantic Scholar citation counts, sorts and keeps `--limit`, exactly as for the built-in sources. Passing `ctx.since` (a year, or `None`) to the index is optional, but it leaves room for more papers from those years among the hits.
- `ctx.record(title=..., url=..., **fields)` builds a `SourceRecord` with this source's name; `source_id` defaults to the URL and any other `SourceRecord` field may be given. Fill in the identifiers the index knows (`doi`, `arxiv_id`, `openreview_id`, `openalex_id`): citation counts, `paper show` and `paper fetch` use them, so a hit without one of them cannot be shown or fetched. Give `paper_date`, or `venue_year` when only the year is known; `--since` drops papers with neither.
- `description` names the index and what it covers, like the built-in "arXiv (preprints)"; agents choose a source by it.
- HTTP errors are reported as `europepmc: HTTP 503`, without the URL. Raise `SourceError("Europe PMC", "...")` for a failure the index reports in its response.

Start from [`example_search.py`](../paperglean/resources/plugins/example_search.py) (a catalogue with an optional API key) or the built-in `pubmed` source in [`paperglean/papers/pubmed.py`](../paperglean/papers/pubmed.py) (a real two-step API). Test a source with `run_search` (below), which runs any registered source whether or not settings list it, then add its name to `search.sources`.
`citations`, `references` and `similar` stay with Semantic Scholar, and `paper show` resolves refs through the built-in sources; a search source adds keyword search only.

## LLM backends and screening rubrics

An **LLM backend** makes PaperGlean's structured calls (screening, cluster names, the `check` test) over another provider protocol. Register a factory with `@llm_backend("name", options=..., needs_api_key=..., env=...)`; its client's `complete(request)` returns `LLMResult(output, usage)`, raises `LLMError(transient=True)` for outages and `LLMOutputError` for an unusable reply. Users select it with `llm.backend`.
Start from [`example_llm_backend.py`](../paperglean/resources/plugins/example_llm_backend.py) (OpenAI-compatible Chat Completions) and read [LLM backends](llm-backends.md).

A **contribution profile** adds a field's contribution types and scoring guidance to an existing rubric without copying its prompt: `register_profile(ContributionProfile(id=..., rubric="ml", choice=..., calibration=..., types=(ContributionType(...), ...)))`. A **rubric** (`register_rubric(Rubric(...))`) replaces the whole instruction template and output schema. Users enable them under `screening` (`rubric`, `profiles`).
A profile may bring its own card rules (`card=`); without them its papers' card text follows the `ml` profile's. The built-in `ai4bio` profile in [`paperglean/screen/ai4bio.py`](../paperglean/screen/ai4bio.py) is a complete example; read [Screening rubrics](rubrics.md), including which output fields a rubric's schema must keep.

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

`env=` works the same on `@search_source`, `@journal`, `@conference`, `@feed`, `@embedding_provider`, `@llm_backend` and `VenueSpec(..., env=(...))`. The family factories take no `env=`, because their sources read no keys.
Names use uppercase letters, digits and `_`; a single string counts as one name.

How a value reaches the plugin:

1. PaperGlean imports plugins, collecting every declared name.
2. Loading settings reads each declared name, along with PaperGlean's own keys, from the process environment, or else from `user/shared/.env`. The process environment wins.
3. Ingest passes these values as `IngestContext.env`, the full-text chain as `FetchContext.env`, and a search as `SearchContext.env`. A variable that is unset is missing from `ctx.env`, so use `ctx.env.get(...)`.

`paperglean check` warns (it does not fail) about every declared variable that is unset, naming the plugin and the variable, and never prints values.
Users add the key to `user/shared/.env` themselves; agents never read or edit that file.

In paper-server, the same declaration makes `load_env` read the name from the server's environment or `.env`, and `paper-server check` reports which declared keys are set.

## Testing plugins offline

[`paperglean.testing`](../paperglean/testing.py) runs a plugin with canned HTTP responses: no network, no pacing sleeps, and no registrations leaking between tests. It needs neither pytest nor respx, so it works with any test runner.

```python
from datetime import date

import pytest
from paperglean.plugin import ExtractionError
from paperglean.testing import plugin_scope, run_feed, run_fetcher, run_search, run_venue, source_record

FEED = open("tests/feed.xml").read()
LISTING = [{"title": "New preprint", "abstract": "...", "url": "https://...", "posted": "2026-11-26"}]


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


def test_feed(scope):
    scope.load("src/my_plugins/feed.py")
    run = run_feed("my_preprints", http={"https://api.preprints.example/new": LISTING}, today=date(2026, 11, 27))
    assert [record.title for record in run.records] == ["New preprint"]   # since defaults to 2026-11-26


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


def test_search(scope):
    scope.load("my_plugins.search")
    run = run_search("europepmc", "malaria vaccines", since=2024, http={
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search": {"resultList": {"result": [...]}},
    })
    assert run.records[0].doi == "10.1234/x"
```

- `run_venue(id, http=..., year=, since=, limit=, options=, env=, decision_overrides=, today=)` validates `options` like settings do, runs a conference's `editions` and picks `year` (default: the newest) within the supported window, and returns `records`, `stats` (the `ctx.count` counters), `year`, `editions` and `requests`.
- `run_feed(id, http=..., since=, today=, limit=, options=, env=)` runs a feed the way a daily run collects it: `since` defaults to a first run's start, records outside `since`..`today` are dropped, and it returns `records`, `stats` and `requests`.
- `run_fetcher(name, record, http=..., env=)` returns `result` and `requests`; errors such as `ExtractionError` are raised unchanged.
- `run_search(name, keywords, http=..., since=, env=, max_results=)` returns the source's `records`, in its order and before PaperGlean's year filter, sorting and limit, and `requests`. HTTP errors become `SourceError` as in PaperGlean; other errors are raised unchanged.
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

For paper-server (exported with `paperglean mcp export`), fetchers import from `paper_server.fetchers` and search sources from `paper_server.search_sources` instead of `paperglean.plugin`, and the entry-point group is `paper_server.plugins`. Ship a separate module for each group if one package supports both.

## Load order and origins

Every PaperGlean command that reads settings, and the local card server, loads plugins before it reads settings or profiles:

1. built-in venues, fetchers and search sources;
2. `*.py` files in `<PAPERGLEAN_HOME>/shared/plugins/` (default `user/shared/plugins/`), in file-name order, skipping names that start with `_`;
3. entry points in the `paperglean.plugins` group, sorted by distribution name and then entry-point name.

The first plugin to register an id keeps it. A later plugin that registers the same venue id, venue name, fetcher name or search source name fails to load, and the error names the plugin that registered it first: a file path, or the distribution, version and entry point.
A plugin that raises during import is reported and skipped. Anything it registered before the error is removed, and the other plugins still load.
`paperglean check` prints one line per plugin: `PASS` with what it registered, `FAIL` with the import error, and `WARN` for each declared variable that is unset.

## API stability

`paperglean.plugin.API_VERSION` is `2`. Version 2 made `route` a required argument of `@journal`, `@conference`, `@feed` and `crossref_journal` (and a field `VenueSpec` must set), and added `pmid`, `pmcid` and `preprint_doi` to `Record` and `SourceRecord`: add `route="ml"` to an ML plugin, or `route="ai4bio"` to a biology one. Within one version, changes are additive only: new exports, new optional keyword arguments, and new fields with defaults on `Record`, `VenueSpec`, `IngestContext`, `FetchContext`, `SearchContext` and `Document`.
Anything else, such as a removed or renamed name, parameter or field, raises `API_VERSION`, and the changelog explains how to migrate.
`tests/test_plugin_api.py` freezes this surface, so an accidental break fails PaperGlean's own test suite.
A plugin that needs a newer feature can check it at import time, for example `if not hasattr(paperglean.plugin, "name"): raise ImportError("needs a newer PaperGlean")`, and PaperGlean will report that message.
