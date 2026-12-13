# Seed research standard

Use this standard for initial topics and any newly added topic.

## 1. Role

Seeds alone define each topic's Members: the topic's Membership Model (a per-topic logistic regression) learns from them against random pool papers, and no rating ever changes it. The model sees each paper only through the embedding of its **title + abstract**, so seed titles and abstracts must represent the topic core, and seed quality sets which papers the topic reads for as long as the seeds stay.

## 2. Inputs

- Topic `id`, `name`, `description` (from `user/<user_id>/profile.yaml`)
- Optional user hints: must-include papers, excluded papers or subtopics
- Profile `quality_preferences` and `negative_constraints`
- Confirmed seeds of other topics (to avoid overlap)

## 3. Selection criteria

| Criterion | Requirement |
|---|---|
| On target | Core problem or method matches `description`; incidental technique use or passing abstract mentions do not count |
| Facet coverage | Split `description` into 2–4 facets (e.g., ICL: mechanisms, theory, capability limits); >=1 paper per facet |
| Mostly recent | >=50% from the last 3 years (terminology and problems shift, and the model judges new papers); 1–2 foundational classics allowed |
| Reliable quality | Top venue/journal or notably high citations for its cohort; prioritize `quality_preferences.prefer` (e.g., principled methods, theory) |
| Concrete abstract | Clearly states problem and method; skip promotional abstracts |
| No duplicates | At most one paper per author follow-up series or method variant |

Exclude:
- Surveys and position papers (broad abstracts dilute the Membership Model)
- Pure benchmark or dataset papers, unless the topic is about evaluation
- Papers matching `negative_constraints` or `quality_preferences.avoid`
- Papers already seeded in another topic; if a paper straddles two topics, place it only in the closest match or omit it

## 4. Procedure

1. **Split facets:** break `description` into 2–4 facets (one sentence each).
2. **Gather 15–25 candidates:**
   - Search with 2–3 keyword sets per facet using your own tools or [PaperGlean's paper tools](../AGENTS.md#paper-tools) (e.g., `paperglean paper search s2|arxiv|openreview|openalex|pubmed`, with `pubmed` for biology and biomedical topics; `paperglean check` lists the sources `search.sources` enables, including ones plugins add).
   - From 1–2 recognized landmark papers, inspect citing and similar papers (e.g., `paperglean paper citations <ref>`, `paperglean paper similar <ref>...`).
   - Add user-specified must-include papers directly.
3. **Screen abstracts:** read each candidate's title and abstract; log facet, year, venue, citations, on-target status, and exclusion reason (if excluded).
4. **Select 5–8 seeds** meeting all Section 3 criteria.
5. **Verify identifiers** (never write IDs from memory): run `paperglean paper show` on each seed; it resolves refs exactly as `paperglean check` does.
   - With arXiv ID: `paperglean paper show arxiv:<id>` must return the intended title; record `arxiv:<id>`.
   - Without arXiv ID but with a DOI (journal articles, bioRxiv preprints): `paperglean paper show doi:<doi>` must return the intended title; record `doi:<doi>` (resolved via Semantic Scholar, then OpenAlex).
   - With neither: `paperglean paper show title:"<exact title>"` must succeed; record the printed title as `title:` (resolved via arXiv, OpenReview, Semantic Scholar, then OpenAlex; requires an exact normalized-title match with an abstract).
6. **Write the proposal** (Section 5).

## 5. Proposal output

Write `user/<user_id>/seed-proposals/<topic_id>.md` with:

1. **Copy-paste YAML:**
   ```yaml
   seeds:
     - arxiv:2401.00001
     - title: "Exact Title Of A Paper Without arXiv Id"
   ```
2. **Seed table:** identifier, title, year, venue, citations, facet, one-sentence rationale.
3. **Near-miss exclusions:** 3–5 papers with exclusion reasons so the user can verify topic boundaries.
4. **Suggested `description` edits** (if too broad, too narrow, or missing key facets).

Show the proposed diff and get confirmation before writing seeds to `user/<user_id>/profile.yaml`.

## 6. Checklist

- [ ] 5–8 seeds, all identifiers verified
- [ ] >=1 paper per facet
- [ ] >=50% from the last 3 years
- [ ] No surveys, position papers, duplicate variants, or hits on `negative_constraints` / `avoid`
- [ ] No overlap with other topics' seeds
- [ ] Near-miss exclusions included

## 7. Validate approved seeds

After writing the approved profile diff, run `paperglean check` to resolve and embed seeds immediately. Confirm >=5 seeds resolve per active topic; investigate unresolved seeds, confirm any replacement diff before writing, and rerun `paperglean check`.

Review the trained Membership Models via `paperglean health` (`topics.membership_status`) and `user/<user_id>/data/gate/<topic_id>.yaml`: for the latest training including these seeds, verify every `seeds` entry has `status: ok`, `members` is plausible for the topic, and >=7 titles in `metrics.pool_top10` (its unread Members it scores highest) fit the topic. Check the topic's `seed_median_rank` and `attention`: `seeds_poorly_recovered` means the seeds do not describe one coherent area, so add seeds for the part the user cares about or split the topic (see [Manage topics](topics.md)). If membership misses, propose seed or description edits and confirm before modifying the profile.

## 8. Constraints

- PaperGlean commands share pacing and cooldowns across processes for arXiv, Semantic Scholar, OpenAlex, OpenReview, and journal and proceedings hosts. For your own queries, space arXiv API requests at least 5 seconds apart, arxiv.org page requests at least 20 seconds apart, and Semantic Scholar requests at least 1.5 seconds apart.
- Use only topic-related search terms; never include the user's name, email, or other personal info.
- Research multiple topics sequentially if needed, then cross-check all topics for overlap.
