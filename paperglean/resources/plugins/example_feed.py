"""Example PaperGlean feed plugin: new papers from a preprint server's JSON listing.

A feed is a source of new papers that every daily run collects, like arXiv. PaperGlean does not
load this file. To use it as a starting point, copy it into `<PAPERGLEAN_HOME>/shared/plugins/`
(by default `user/shared/plugins/`), give the feed its own id and name, point `api_url` at the
server's listing, and enable it for a user:

    # user/<user_id>/settings.yaml
    sources:
      example_feed:
        api_url: https://preprints.example.org/api/new
        subjects: [bioinformatics]

    # user/<user_id>/profile.yaml: the reader's feeds, and each active topic's Interest count (feeds have no
    # Explore queue)
    feeds: [arxiv, example_feed]        # the daily run collects exactly these, in this order
    topics:
      - id: t_example
        interest: { arxiv: 3, example_feed: 1 }

Then try it without changing the pool:

    paperglean ingest example_feed --dry-run
    paperglean ingest example_feed --since 2026-11-01 --limit 20   # a small trial or backfill

Rules for feeds:
- Yield the papers published from `ctx.since` to `ctx.today`. `ctx.since` is the day after the
  feed's last completed daily collection (the weekday before today on its first run), so a feed
  that missed a day catches up; papers older than `arxiv_window_days` age out and are not screened.
- Use `ctx.client` and list every host in `hosts` with the minimum seconds between requests.
- Yield `Record(...)`. PaperGlean fills the source, bucket and venue name (stored papers are
  matched by the feed's name: never rename it). Count skipped items with `ctx.count(...)`.
- Raise on failure; the daily run records the error under its feed and goes on with the others.
- Test it offline with `paperglean.testing.run_feed` (see `docs/plugins.md`).
"""

from collections.abc import Iterator, Mapping
from datetime import date
from typing import Any

from paperglean.plugin import IngestContext, Record, feed

DEFAULT_API = "https://preprints.example.org/api/new"


def options(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate `sources.example_feed` from settings; raise ValueError to reject it."""
    unknown = set(raw) - {"api_url", "subjects"}
    if unknown:
        raise ValueError(f"unknown options {', '.join(sorted(unknown))} (allowed: api_url, subjects)")
    api_url = raw.get("api_url", DEFAULT_API)
    if not isinstance(api_url, str) or not api_url.startswith("https://"):
        raise ValueError("api_url must be an https:// URL")
    subjects = raw.get("subjects", [])
    if not isinstance(subjects, list) or not all(isinstance(subject, str) and subject for subject in subjects):
        raise ValueError("subjects must be a list of strings")
    return {"api_url": api_url, "subjects": subjects}


@feed("example_feed", name="Example Preprints", route="ml", hosts={"preprints.example.org": 1.0}, options=options)
def fetch(ctx: IngestContext) -> Iterator[Record]:
    params = {"from": ctx.since.isoformat(), "to": ctx.today.isoformat()}
    if ctx.options["subjects"]:
        params["subject"] = ",".join(ctx.options["subjects"])
    while True:
        response = ctx.client.get(ctx.options["api_url"], params=params)
        response.raise_for_status()
        page = response.json()
        for item in page["items"]:
            if not item.get("abstract"):
                ctx.count("skipped_no_abstract")
                continue
            yield Record(
                title=item["title"],
                abstract=item["abstract"],
                authors=tuple(item.get("authors", ())),
                paper_date=date.fromisoformat(item["posted"]),
                url=item["url"],
                pdf_url=item.get("pdf"),
                doi=item.get("doi"),
                source_id=item.get("id"),
            )
        if not page.get("next"):
            return
        params = {**params, "cursor": page["next"]}
