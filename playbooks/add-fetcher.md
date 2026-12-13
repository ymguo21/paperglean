# Add or reorder full-text sources

Screening (`paperglean daily`), deep reading, and `paperglean paper fetch` read a paper's full text by trying, in order, the **fetchers** of one **route**. There are two routes, each a list in settings:

- `fulltext.ml` for arXiv and OpenReview papers and ML conferences and journals (arXiv, ICLR, ICML, NeurIPS, COLT, JMLR);
- `fulltext.ai4bio` for journal articles with a DOI, PubMed or PMC records, and bioRxiv (Nature Machine Intelligence, the PubMed journals, the bioRxiv feed). It reads the published version first and preprints after it.

Every venue and feed declares its route, so screening uses the route of the paper's venue and the deep-read message passes it on; `paperglean paper fetch <ref> --route ml|ai4bio` names it explicitly. The first readable text is used, and figure pages come from the first usable PDF. A fetcher not listed in a route never runs on it. `meta.json` records the `route`, the `text_source` and `text_version` (`published` or `preprint`, null when the source does not say).

| Fetcher | Source |
|---|---|
| `arxiv_html` | arXiv HTML (text only, no figures), by arXiv ID or an exact arXiv title match |
| `arxiv_pdf` | arXiv PDF |
| `venue_pdf` | The PDF link the venue listing gave at ingest |
| `openreview_pdf` | OpenReview PDF through the logged-in API |
| `openalex_pdf` | Open-access PDF locations from OpenAlex, by DOI, arXiv DOI, or exact title (optional `OPENALEX_API_KEY`) |
| `s2_pdf` | Semantic Scholar's open-access PDF link |
| `biorxiv` | bioRxiv's requester-pays S3 bucket, read with the reader's AWS keys (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, optional `AWS_SESSION_TOKEN`) and billed to their account, a few hundred kilobytes a paper: the JATS XML of a bioRxiv record, or of the preprint a journal article names. Fails at once without the keys. **The bucket's layout is not verified yet** (see `paperglean/papers/biorxiv.py`) |
| `pmc` | PubMed Central: the JATS XML from the open copy on AWS (else NCBI E-utilities), by PMC ID or through NCBI's ID converter from the DOI or PMID, with the PDF of the same version for figure pages |

Default orders: `ml: [arxiv_html, arxiv_pdf, venue_pdf, openreview_pdf, openalex_pdf, s2_pdf]` and `ai4bio: [pmc, venue_pdf, biorxiv, arxiv_html, arxiv_pdf, openalex_pdf, s2_pdf]`. The arXiv title lookup runs only when an arXiv fetcher's turn comes, so putting other sources first avoids it for papers they cover. A fetcher that lacks the identifier it needs (an OpenReview ID, a DOI or PMID for `pmc`) fails at once without a request.

Journal articles reach PubMed Central two to six weeks after PubMed lists them. When every fetcher of the `ai4bio` route finds nothing for a paper published fewer than `fulltext.retry_days` (56) days before the run, screening leaves it for a later day instead of failing it for good.

## Reorder or disable

1. Read the effective orders from `paperglean/resources/settings.yaml` and `user/<user_id>/settings.yaml`, and ask which route the change is for.
2. Propose the full list for that route under `fulltext.ml` or `fulltext.ai4bio` in `user/<user_id>/settings.yaml`. A user list replaces that route's default entirely, so include every fetcher to keep; the other route keeps its default. Show the diff and get confirmation before writing:

   ```yaml
   fulltext:
     ml: [openalex_pdf, arxiv_html, arxiv_pdf, venue_pdf, openreview_pdf, s2_pdf]
   ```

3. Run `paperglean check`; an unknown or duplicate name fails settings validation. Try one known paper with `paperglean paper fetch <ref> --route <route>` and read `text_source`, `text_version`, `figure_source`, and `failures` in the printed directory's `meta.json`.

The order affects which text the screener reads (arXiv HTML has no figures; PDF text can differ slightly), and earlier screenings are not redone. Papers whose extraction already failed permanently keep that result; to retry them with new fetchers, see [`oneoff/clear_extract_failures.py`](../oneoff/clear_extract_failures.py) and its README, and confirm with the user before running it.

## Add a fetcher

1. Confirm the source can legally serve the PDFs and how to find a paper there (DOI, arXiv ID, title). Prefer an official API.
2. If an installed package already provides the fetcher, ask the user to install it (see [Install a packaged plugin](#install-a-packaged-plugin)) and skip to step 3. Otherwise write `user/shared/plugins/<name>.py` (shared by every user; the user's own file, never tracked by Git), starting from [`example_fetcher.py`](../paperglean/resources/plugins/example_fetcher.py):

   ```python
   from paperglean.plugin import ExtractionError, fetcher

   @fetcher("my_library_pdf", hosts={"library.example.org": 1.0}, description="My Library PDF", version="published")
   def my_library_pdf(ctx):
       if not ctx.record.doi:
           raise ExtractionError("no DOI")
       return ctx.download(f"https://library.example.org/pdf/{ctx.record.doi}", "no PDF URL")
   ```

   - `ctx.record` is the paper (title, `doi`, `arxiv_id`, `openreview_id`, `url`, `raw`), `ctx.client` an HTTP client with shared pacing, `ctx.env` the provider keys, and `ctx.arxiv_id()` a lazy arXiv ID lookup.
   - Return PDF bytes (`ctx.download(url, reason)` validates and bounds them and skips URLs another fetcher already tried), a text-only `Document`, or `None` to step aside.
   - Raise `ExtractionError` when the source will never have the paper, and `TransientPDFError` when a later day may succeed (rate limits, outages). Any other exception is logged and treated as transient, so a plugin bug never fails papers permanently.
   - `description` is a short phrase naming the source; paper-server's `fetch` tool describes the configured routes with it. `version` says whether the source holds the published version (`"published"`) or a preprint (`"preprint"`); omit it when it may hold either.
   - Fail at once with `ExtractionError` when the record lacks the identifier the source needs, before any request. `ctx.route` names the route the chain runs and `ctx.figures` whether the caller wants figure pages (screening does not), so a source that serves text and a separate PDF can skip the PDF.
   - List every host the fetcher calls in `hosts` with the minimum seconds between requests. Hosts PaperGlean already paces keep their shared schedule. Never send the user's name or email to the source unless they ask.
   - Read credentials only from `ctx.env`. A source that needs its own key declares it, for example `@fetcher("my_library_pdf", hosts={...}, env=("MY_LIBRARY_API_KEY",))`; PaperGlean then loads that variable from the environment or `user/shared/.env` into `ctx.env`. Return `None` while the key is unset. Ask the user to add the key to `user/shared/.env` themselves: name the variable, and never read, print or edit that file.
   - Test it offline with `paperglean.testing` (`plugin_scope`, `run_fetcher`, canned responses). See [docs/plugins.md](../docs/plugins.md#testing-plugins-offline).
3. Run `paperglean check`. It lists each plugin and what it registered, fails on a plugin that does not import, and warns about a declared variable that is unset. Then test without changing settings: `paperglean paper fetch <ref> --route <route> --via my_library_pdf` on a paper the source has and one it lacks, and check `meta.json`.
4. Add the name to `fulltext.ml` or `fulltext.ai4bio` as in [Reorder or disable](#reorder-or-disable).

For paper-server (exported with `paperglean mcp export`), put the same file in the server's `plugins/` directory, import from `paper_server.fetchers` instead of `paperglean.plugin`, and list the name in `PAPER_FETCH_ORDER_ML` or `PAPER_FETCH_ORDER_AI4BIO` in its `.env`. Declared keys go in the same `.env`. The MCP `fetch` tool's description lists the configured routes, and its `via` parameter accepts any registered fetcher, so a new one can be tried there before it joins a route.

## Install a packaged plugin

Plugins can also come as Python packages that advertise modules in the `paperglean.plugins` entry-point group. A plugin runs with the user's privileges, so confirm the user trusts the package before installing it. From the PaperGlean checkout, the user or agent runs `uv pip install <package>` (or a local path), then `paperglean check` to confirm the plugin loaded and to see its origin. A plain `uv sync` removes packages that `uv.lock` does not list, so reinstall after one, or use `uv sync --inexact`. Packaging and load order are described in [docs/plugins.md](../docs/plugins.md).
