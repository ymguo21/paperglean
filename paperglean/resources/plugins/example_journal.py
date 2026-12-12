"""Example PaperGlean venue plugin: a journal read from its RSS feed.

PaperGlean does not load this file. To use it as a starting point, copy it into
`<PAPERGLEAN_HOME>/shared/plugins/` (by default `user/shared/plugins/`), give the venue its own
id and name, and point `feed_url` at the journal's feed:

    # user/<user_id>/settings.yaml (optional; the defaults below apply otherwise)
    sources:
      example_journal:
        feed_url: https://journal.example.org/rss.xml

Then try it without changing the pool, and ingest:

    paperglean ingest example_journal --dry-run
    paperglean ingest example_journal --limit 20

The venue id can now appear in the profile: in Explore quotas (`quotas.explore.example_journal: 1`)
and in a topic's published venues (`interest.published.venues: [iclr, example_journal]`).
`paperglean check` lists the venue and reports the file if importing it fails.

Rules for plugins:
- Use `ctx.client` for HTTP requests. List every host the plugin requests in `hosts` with the
  minimum seconds between requests; PaperGlean paces each host across processes.
- Yield `Record(...)`. PaperGlean fills the source, bucket and venue name, drops records
  published before `ctx.since`, and stops at `ctx.limit`. Skip papers without an abstract, or
  count them with `ctx.count("skipped_no_abstract")` so they show up in the ingest stats.
- Read settings from `ctx.options`, validated by `options`. A source that needs an API key declares
  it with `env=("NAME",)` and reads it from `ctx.env`; never print or log `ctx.env`.
- Test it offline with `paperglean.testing` (see `docs/plugins.md`).
"""

from collections.abc import Iterator, Mapping
from datetime import date
from typing import Any

import feedparser

from paperglean.plugin import IngestContext, Record, journal

DEFAULT_FEED = "https://journal.example.org/rss.xml"


def options(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate `sources.example_journal` from settings; raise ValueError to reject it."""
    unknown = set(raw) - {"feed_url"}
    if unknown:
        raise ValueError(f"unknown options {', '.join(sorted(unknown))} (allowed: feed_url)")
    feed_url = raw.get("feed_url", DEFAULT_FEED)
    if not isinstance(feed_url, str) or not feed_url.startswith("https://"):
        raise ValueError("feed_url must be an https:// URL")
    return {"feed_url": feed_url}


@journal("example_journal", name="Example Journal", route="ml", hosts={"journal.example.org": 1.0}, options=options)
def fetch(ctx: IngestContext) -> Iterator[Record]:
    response = ctx.client.get(ctx.options["feed_url"])
    response.raise_for_status()
    for entry in feedparser.parse(response.content).entries:
        stamp = entry.get("published_parsed") or entry.get("updated_parsed")
        if not stamp or not entry.get("link") or not entry.get("title"):
            continue
        abstract = " ".join(entry.get("summary", "").split())
        if not abstract:
            ctx.count("skipped_no_abstract")
            continue
        yield Record(
            title=" ".join(entry.title.split()),
            abstract=abstract,
            authors=tuple(author.get("name", "") for author in entry.get("authors", ()) if author.get("name")),
            paper_date=date(*stamp[:3]),
            url=entry.link,
            pdf_url=next((link.href for link in entry.get("links", ()) if link.get("type") == "application/pdf"),
                         None),
            doi=entry.get("prism_doi"),
        )
