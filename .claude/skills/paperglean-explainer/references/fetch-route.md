# Fetch Route

Every paper-server `fetch` names a `route`, the full-text sources it tries in order; choose it by where the paper is published, not by its field:

- `ai4bio` for a journal article outside ML journals or in Nature Machine Intelligence, a PubMed or PMC record and a bioRxiv preprint: it reads the published version first, then preprints.
- `ml` for arXiv and OpenReview papers, ML conferences and journals, and any paper its record leaves undecided: it reads arXiv first.

A route given with the request wins; for a paper given by title, choose by the venue and identifiers `show` returns.
Pass the same route on every later call for that paper.
When the route finds no full text, try the other route once if the paper also has a version of that kind, such as a journal version of a conference paper; otherwise fall back as your instructions say.
Record with the version read whether it is the published version or a preprint, from the summary's `text_version`.
