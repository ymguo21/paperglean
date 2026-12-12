"""Example PaperGlean full-text fetcher plugin: a library API that needs its own key.

PaperGlean does not load this file. To use it as a starting point, copy it into
`<PAPERGLEAN_HOME>/shared/plugins/` (by default `user/shared/plugins/`), rename the fetcher and
the variable, and point it at the real API. Then add the key to `user/shared/.env` yourself
(never paste it into a chat):

    EXAMPLE_LIBRARY_API_KEY=...

Try it on one paper without changing settings, then add it to `fulltext.ml` or `fulltext.ai4bio`:

    paperglean paper fetch doi:10.1234/example --route ai4bio --via example_library_pdf

`env=` declares the variable: PaperGlean loads it from the environment or `.env` into `ctx.env`,
and `paperglean check` warns while it is unset. Without a key this fetcher steps aside (returns
None) instead of failing, so the papers it skipped are tried again once the key is set.

Rules for fetchers:
- Use `ctx.client` or `ctx.download` for HTTP requests, and list every host in `hosts` with the
  minimum seconds between requests.
- Raise `ExtractionError` when the source will never have the paper, `TransientPDFError` when a
  later day may succeed (rate limits, outages).
- Read credentials only from `ctx.env`. Never print, log or embed them in error messages.
"""

from paperglean.plugin import ExtractionError, FetchContext, TransientPDFError, fetcher

API = "https://library.example.org/api/v1"
KEY = "EXAMPLE_LIBRARY_API_KEY"


@fetcher("example_library_pdf", hosts={"library.example.org": 1.0}, env=(KEY,), description="the example library's PDF")
def example_library_pdf(ctx: FetchContext) -> bytes | None:
    key = ctx.env.get(KEY)
    if not key:
        return None
    if not ctx.record.doi:
        raise ExtractionError("no DOI")
    response = ctx.client.get(f"{API}/works", params={"doi": ctx.record.doi},
                              headers={"Authorization": f"Bearer {key}"})
    status = response.status_code
    if status in (401, 403, 429) or status >= 500:  # a fixed key or a later day may succeed
        raise TransientPDFError(f"library API returned HTTP {status}")
    if status >= 400:
        raise ExtractionError(f"library API returned HTTP {status}")
    return ctx.download(response.json().get("pdf_url"), "no PDF in the library")
