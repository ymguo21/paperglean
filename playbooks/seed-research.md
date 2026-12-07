# Seed research standard

Use this standard for initial topics, any newly added topic, and any topic being re-seeded.

## 1. Role

A topic's seeds decide what belongs to it. PaperGlean trains each topic's *membership model* on its seeds alone
(ratings only reorder papers inside the topic), and a paper belongs to the topic when that model scores it 0.5 or
more. The model sees only **title + abstract**, so seed titles and abstracts must state the topic's problems
plainly.

A topic is a set of *facets*: the sub-areas a researcher would name when describing it. Seeds are chosen per
facet and recorded per facet in the profile. Each declared facet becomes an anchor: its member papers are
grouped around its seeds, and the Interest queue spreads a topic's cards over its facets instead of the densest
corner. A sub-area with no seeds either falls outside the topic or is lumped into whatever facet sits nearest, so
facet coverage matters more than the number of seeds.

## 2. Inputs

- Topic `id`, `name`, `description` (from `user/<user_id>/profile.yaml`, or the draft agreed with the user)
- Optional user hints: must-include papers, excluded papers or sub-areas
- Profile `negative_constraints`
- Confirmed seeds and facets of other topics (to avoid overlap)

`quality_preferences` are not an input. Taste belongs to screening, which judges every card against them; letting
them pick seeds would shape the boundary of the topic around the user's taste instead of its content.

## 3. Find the facets bottom-up

Do not split the description top-down into facets you expect. Find the sub-areas the literature actually has, then
compare them with the description:

1. **Survey taxonomies.** Find 1–3 recent surveys of the topic (`paperglean paper search s2 "<topic> survey"
   --since <year - 3>`) and read their taxonomy or section structure (`paperglean paper fetch <ref> --sections
   main`). Surveys are a source of facets, never seeds.
2. **Citation neighbourhood.** From 2–3 recognized landmark papers, list the papers citing and similar to them
   (`paperglean paper citations <ref>`, `paperglean paper similar <ref>...`) and group them by sub-problem.
3. **Pool preview.** Draft the topic with the facets found so far and 1–2 seeds each, and run
   `paperglean discover --draft <file>` (Section 6). Its *discovered* facets are groups of member papers no
   declared facet claims: each is either a missing facet, a neighbouring topic leaking in, or noise.
4. **Reconcile with the description.** Keep a facet when it is in scope of the description; extend the
   description (with the user's agreement) when the literature has an in-scope facet it does not name; drop a
   facet the description excludes.

Aim for **5 to 8 facets for a broad topic and 2 to 4 for a narrow one**. Two facets the diagnostics cannot tell
apart are one facet (Section 6).

## 4. Choose seeds per facet

| Criterion | Requirement |
|---|---|
| Belongs to the facet | The paper's core problem or method is the facet's; incidental technique use or a passing mention does not count. Choose only for belonging, not for quality or taste |
| 2–3 per facet | Roughly the same number in every facet, so the membership model does not lean toward one facet |
| Mostly recent | >=50% from the last 3 years (terminology shifts); 1–2 foundational classics allowed across the topic |
| Concrete abstract | Clearly states the problem and method; skip promotional abstracts |
| No duplicates | At most one paper per author follow-up series or method variant |

Exclude:
- Surveys and position papers (broad abstracts dilute the model)
- Pure benchmark or dataset papers, unless the facet is about evaluation
- Papers matching `negative_constraints`
- Papers already seeded in another topic; a paper straddling two topics goes in the closest one or nowhere
- A paper that belongs to two facets of the topic: choose a clearer one for each facet

## 5. Procedure

1. **Find facets** (Section 3) and write one sentence per facet.
2. **Gather candidates**, 4–6 per facet: keyword searches per facet with your own tools or
   [PaperGlean's paper tools](../AGENTS.md#paper-tools) (`paperglean paper search s2|arxiv|openreview|openalex`;
   `paperglean check` lists the sources `search.sources` enables, including plugins such as the optional PubMed
   source), the citation neighbourhood from Section 3, and the top titles of the preview's facets. Add papers the
   user requires.
3. **Screen abstracts:** log each candidate's facet, year, venue, on-target status, and exclusion reason.
4. **Select 2–3 seeds per facet** meeting Section 4.
5. **Verify identifiers** (never write IDs from memory) with `paperglean paper show`, which resolves refs exactly
   as `paperglean check` does:
   - With an arXiv ID: `paperglean paper show arxiv:<id>` must return the intended title; record `arxiv:<id>`.
   - Without: `paperglean paper show title:"<exact title>"` must succeed; record the printed title as `title:`.
6. **Run the preview** on the draft (Section 6) and act on it.
7. **Write the proposal** (Section 7).

## 6. Preview and diagnostics

Write the draft topic as one entry in `profile.yaml`'s format to a scratch file (for example
`user/<user_id>/seed-proposals/<topic_id>.draft.yaml`) and run:

```sh
paperglean discover --draft user/<user_id>/seed-proposals/<topic_id>.draft.yaml
```

It looks up and embeds seeds not yet in the pool (no LLM call) and prints:

- `seeds`: how many were found; `missing` lists references that did not resolve.
- `members`: papers the draft's membership model takes in, and `candidates`, those still unscreened.
- `facets`: the declared facets, then the discovered ones, each with `members`, `candidates`, `keywords` and
  `top_titles`. A declared facet also shows:
  - `own_seed_rank`: its seeds ranked by a model trained without them (rank 1 is best). High ranks (tens or more)
    mean the facet depends on its own seeds: keep them. Ranks near 1 mean the other facets' seeds already reach
    it; it may still be a distinct sub-area worth its own share of cards, but check it is not part of another facet.
  - `closer_to`: other facets with how many of its seeds sit nearer their anchor than its own.
  - `attention`: `overlaps` (half or more of its seeds sit nearer one other facet, named in `overlaps_with`),
    `no_members` (it claims no paper beyond its seeds), `no_seeds` (none resolved).
- `near_topics`: for each existing topic, the share of the draft's members it already takes in.

Act on it:

- **Overlapping facets:** merge them, or re-seed one so its seeds are typical of it alone.
- **A facet without members:** its seeds are outliers or the pool has nothing there yet; re-seed, or drop the
  facet if the pool will not hold such papers.
- **Discovered facets:** read their keywords and top titles. An in-scope sub-area becomes a declared facet with its
  own seeds; a neighbouring topic means the description or seeds reach too far (narrow them, or add a
  `negative_constraints` line); a mixed group needs no action.
- **High `near_topics` share:** the topics overlap; move seeds or sharpen the descriptions.

Rerun the preview after each change.

## 7. Proposal output

Write `user/<user_id>/seed-proposals/<topic_id>.md` with:

1. **Copy-paste YAML** in the profile's format:
   ```yaml
   facets:
     - id: mechanisms
       name: "Mechanisms"
       description: "The circuits and internal representations that carry it."
       seeds:
         - arxiv:2401.00001
         - title: "Exact Title Of A Paper Without arXiv Id"
   ```
   A facet `id` is short, stable and unique within the topic; PaperGlean keeps a facet's history under it, so keep
   the id when renaming a facet.
2. **Seed table:** identifier, title, year, venue, facet, one-sentence reason it belongs to the facet.
3. **Preview summary:** members and candidates per facet, `own_seed_rank`, flags, and what each discovered facet
   is.
4. **Near-miss exclusions:** 3–5 papers with reasons, so the user can check the topic's boundaries.
5. **Suggested `description` edits**, if facets found in Section 3 are missing from it or it names facets the
   literature does not support.

Show the proposed diff and get confirmation before writing to `user/<user_id>/profile.yaml`.

## 8. Checklist

- [ ] Facets found bottom-up (surveys, citation neighbourhood, preview), 5–8 for a broad topic, fewer for a
      narrow one
- [ ] 2–3 seeds per facet, roughly the same number in each, all identifiers verified
- [ ] Seeds chosen for belonging only; none hits `negative_constraints`; no surveys or duplicate variants
- [ ] Preview run on the final draft: no facet flagged `overlaps` or `no_members` without a stated reason, every
      facet whose `own_seed_rank` is high keeps its seeds, and every discovered facet explained
- [ ] No overlap with other topics' seeds; `near_topics` shares explained
- [ ] Near-miss exclusions included

## 9. Validate approved seeds

After writing the approved profile diff, run `paperglean check` to resolve and embed the seeds. Confirm >=5 seeds
resolve per active topic and that the `Facets` line shows every facet with at least one seed; investigate
unresolved seeds, confirm any replacement diff before writing, and rerun `paperglean check`.

After the next daily run, `paperglean gate-status` shows each topic's `facets` with the same diagnostics as the
preview, and `attention` adds `facets_overlap` or `facet_without_members` when a facet is flagged. The full
report is in `user/<user_id>/data/gate/<topic_id>.yaml` under `facets`. Also check `seed_median_rank`:
`seeds_poorly_recovered` means the seeds do not describe one coherent area (see [Manage topics](topics.md)).

## 10. Constraints

- PaperGlean commands share pacing and cooldowns across processes for arXiv, Semantic Scholar, OpenAlex, OpenReview,
  and journal and proceedings hosts. For your own queries, space arXiv API requests at least 5 seconds apart,
  arxiv.org page requests at least 20 seconds apart, and Semantic Scholar requests at least 1.5 seconds apart.
- Use only topic-related search terms; never include the user's name, email, or other personal info.
- Research multiple topics sequentially if needed, then cross-check all topics for overlap.
