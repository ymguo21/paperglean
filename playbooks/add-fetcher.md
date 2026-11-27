# Add or reorder full-text sources

Screening (`paperglean daily`), deep reading, and `paperglean paper fetch` read a paper's full text by trying the **fetchers** listed in `fulltext.order`. The first readable text is used, and figure pages come from the first usable PDF. Fetchers not listed in `fulltext.order` never run.

| Fetcher | Source |
|---|---|
| `arxiv_html` | arXiv HTML (text only, no figures), by arXiv ID or an exact arXiv title match |
| `arxiv_pdf` | arXiv PDF |
| `venue_pdf` | The PDF link the venue listing gave at ingest |
| `openreview_pdf` | OpenReview PDF through the logged-in API |
| `openalex_pdf` | Open-access PDF locations from OpenAlex, by DOI, arXiv DOI, or exact title (optional `OPENALEX_API_KEY`) |
| `s2_pdf` | Semantic Scholar's open-access PDF link |

Default order: `[arxiv_html, arxiv_pdf, venue_pdf, openreview_pdf, openalex_pdf, s2_pdf]`. The arXiv title lookup runs only when an arXiv fetcher's turn comes, so putting other sources first avoids it for papers they cover.

## Reorder or disable

1. Read the effective order from `paperglean/resources/settings.yaml` and `user/<user_id>/settings.yaml`.
2. Propose the full list under `fulltext.order` in `user/<user_id>/settings.yaml`. A user list replaces the default entirely, so include every fetcher to keep. Show the diff and get confirmation before writing:

   ```yaml
   fulltext:
     order: [openalex_pdf, arxiv_html, arxiv_pdf, venue_pdf, openreview_pdf, s2_pdf]
   ```

3. Run `paperglean check`; an unknown or duplicate name fails settings validation. Try one known paper with `paperglean paper fetch <ref>` and read `text_source`, `figure_source`, and `failures` in the printed directory's `meta.json`.

The order affects which text the screener reads (arXiv HTML has no figures; PDF text can differ slightly), and earlier screenings are not redone. Papers whose extraction already failed permanently keep that result; to retry them with new fetchers, see [`oneoff/clear_extract_failures.py`](../oneoff/clear_extract_failures.py) and its README, and confirm with the user before running it.

## Add a fetcher

1. Confirm the source can legally serve the PDFs and how to find a paper there (DOI, arXiv ID, title). Prefer an official API.
2. If an installed package already provides the fetcher, ask the user to install it (see [Install a packaged plugin](#install-a-packaged-plugin)) and skip to step 3. Otherwise write `user/shared/plugins/<name>.py` (shared by every user; the user's own file, never tracked by Git), starting from [`example_fetcher.py`](../paperglean/resources/plugins/example_fetcher.py):

   ```python
   from paperglean.plugin import ExtractionError, fetcher

   @fetcher("my_library_pdf", hosts={"library.example.org": 1.0}, description="My Library PDF")
   def my_library_pdf(ctx):
       if not ctx.record.doi:
           raise ExtractionError("no DOI")
       return ctx.download(f"https://library.example.org/pdf/{ctx.record.doi}", "no PDF URL")
   ```

   - `ctx.record` is the paper (title, `doi`, `arxiv_id`, `openreview_id`, `url`, `raw`), `ctx.client` an HTTP client with shared pacing, `ctx.env` the provider keys, and `ctx.arxiv_id()` a lazy arXiv ID lookup.
   - Return PDF bytes (`ctx.download(url, reason)` validates and bounds them and skips URLs another fetcher already tried), a text-only `Document`, or `None` to step aside.
   - Raise `ExtractionError` when the source will never have the paper, and `TransientPDFError` when a later day may succeed (rate limits, outages). Any other exception is logged and treated as transient, so a plugin bug never fails papers permanently.
   - `description` is a short phrase naming the source; paper-server's `fetch` tool describes the configured chain with it.
   - List every host the fetcher calls in `hosts` with the minimum seconds between requests. Hosts PaperGlean already paces keep their shared schedule. Never send the user's name or email to the source unless they ask.
   - Read credentials only from `ctx.env`. A source that needs its own key declares it, for example `@fetcher("my_library_pdf", hosts={...}, env=("MY_LIBRARY_API_KEY",))`; PaperGlean then loads that variable from the environment or `user/shared/.env` into `ctx.env`. Return `None` while the key is unset. Ask the user to add the key to `user/shared/.env` themselves: name the variable, and never read, print or edit that file.
   - Test it offline with `paperglean.testing` (`plugin_scope`, `run_fetcher`, canned responses). See [docs/plugins.md](../docs/plugins.md#testing-plugins-offline).
3. Run `paperglean check`. It lists each plugin and what it registered, fails on a plugin that does not import, and warns about a declared variable that is unset. Then test without changing settings: `paperglean paper fetch <ref> --via my_library_pdf` on a paper the source has and one it lacks, and check `meta.json`.
4. Add the name to `fulltext.order` as in [Reorder or disable](#reorder-or-disable).

For paper-server (exported with `paperglean mcp export`), put the same file in the server's `plugins/` directory, import from `paper_server.fetchers` instead of `paperglean.plugin`, and list the name in `PAPER_FETCH_ORDER` in its `.env`. Declared keys go in the same `.env`. The MCP `fetch` tool's description lists the configured chain, and its `via` parameter accepts any registered fetcher, so a new one can be tried there before it joins the order.

## Install a packaged plugin

Plugins can also come as Python packages that advertise modules in the `paperglean.plugins` entry-point group. A plugin runs with the user's privileges, so confirm the user trusts the package before installing it. From the PaperGlean checkout, the user or agent runs `uv pip install <package>` (or a local path), then `paperglean check` to confirm the plugin loaded and to see its origin. A plain `uv sync` removes packages that `uv.lock` does not list, so reinstall after one, or use `uv sync --inexact`. Packaging and load order are described in [docs/plugins.md](../docs/plugins.md).
