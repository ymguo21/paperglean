"""Example PaperGlean search source plugin: a library catalogue searched by keywords.

PaperGlean does not load this file. To use it as a starting point, copy it into
`<PAPERGLEAN_HOME>/shared/plugins/` (by default `user/shared/plugins/`), rename the source and
the variable, and point it at the real API. List it in `search.sources` in your `settings.yaml`
(the first listed source is the default), then search it like a built-in source:

    search:
      sources: [s2, arxiv, openreview, openalex, example_catalog]

    paperglean paper search example_catalog "graph neural networks" --since 2024

The catalogue answers without a key but allows more requests with one, so the key is optional.
To set it, add it to `user/shared/.env` yourself (never paste it into a chat):

    EXAMPLE_CATALOG_API_KEY=...

Rules for search sources:
- Return the catalogue's best hits for `ctx.keywords`, most relevant first. PaperGlean reads at most
  `ctx.max_results` of them, drops papers published before `ctx.since`, adds citation counts,
  sorts and trims them, as it does for every source. Passing `since` to the API is optional.
- Use `ctx.client` for HTTP requests and list every host in `hosts` with the minimum seconds
  between requests. HTTP errors are reported as "example_catalog: HTTP 503" without the URL.
- Fill in the identifiers the catalogue knows (doi, arxiv_id, openalex_id, ...): PaperGlean uses them for
  citation counts, `paper show` and `paper fetch`.
- Read credentials only from `ctx.env`. Never print, log or embed them in error messages.
"""

from datetime import date

from paperglean.plugin import SearchContext, SourceError, SourceRecord, search_source

API = "https://catalog.example.org/api/v1"
KEY = "EXAMPLE_CATALOG_API_KEY"


def _date(value: object) -> date | None:
    try:
        return date.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return None


@search_source("example_catalog", description="Example Catalog (a library catalogue)",
               hosts={"catalog.example.org": 1.0}, env=(KEY,))
def example_catalog(ctx: SearchContext) -> list[SourceRecord]:
    params = {"q": ctx.keywords, "rows": ctx.max_results}
    if ctx.since is not None:
        params["from_year"] = ctx.since
    headers = {"Authorization": f"Bearer {key}"} if (key := ctx.env.get(KEY)) else {}
    data = ctx.client.get(f"{API}/search", params=params, headers=headers).raise_for_status().json()
    if "error" in data:
        raise SourceError("Example Catalog", str(data["error"]))
    return [
        ctx.record(
            title=item["title"], url=item.get("url") or f"https://catalog.example.org/record/{item['id']}",
            source_id=str(item["id"]), abstract=item.get("abstract") or "", authors=item.get("authors") or (),
            paper_date=_date(item.get("published")), venue=item.get("journal"), doi=item.get("doi"),
            arxiv_id=item.get("arxiv"), pdf_url=item.get("pdf"),
        )
        for item in data.get("results", [])
        if item.get("title")
    ]
