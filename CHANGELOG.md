# Changelog

All notable changes to PaperGlean are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.6.0] - 2026-12-12

**This release reads no data or settings from earlier versions.** Move each reader's `user/<user_id>/data/` aside
and set the reader up again (profile, seeds, ingests, daily runs): PaperGlean refuses to open a database that holds
Screenings from before 1.6.0, and the profile and settings changes below are refused with a message giving the new
form. The shared caches in `user/shared/` (embeddings, venue records) and `.env` stay valid.

### Added

- A built-in `ai4bio` contribution profile beside `ml`: the model picks one per paper. `ai4bio` is for papers whose
  main conclusion is about biological data or a biological question and has to be judged by evidence from biology
  (single-cell and genomics above all); it is calibrated against the field's top journals (Nature Methods, Nature
  Biotechnology, Nature Genetics, Genome Biology), uses the deep read's five contribution types (`Computational
  method`, `Foundation model`, `Evaluation study`, `Resource`, `Biological discovery`), and adds soundness checks
  that fire only on what the visible text claims or describes. Its card text is written for an AI researcher moving
  into biology: the data are described as an ML dataset, field terms are explained by what they mean for the data,
  and the gist states the paper's move in ML terms with the reason it closes the gap. The `ai4science` plugin
  example is removed. Papers from chemistry, materials and physics are screened under `ml`.
- The card text gains a fourth part, **Evidence**, written after Result and before the gist: what the main result
  rests on, as the visible text states it, without a grade. For `ml`, one or two sentences on a theorem's
  assumptions or what the experiments cover; for `ai4bio`, what the model was trained and tested on and how the
  test differs, the evidence level (`benchmark split`, `held-out group`, `independent dataset`, `retrospective
  assay`, `prospective assay`), what it is compared against and whether laboratory validation checked it. The
  Cards page shows it after Result, and `paperglean cards`, `deep-read list`, `/api/cards` and the deep-read first
  message carry it as `evidence`.
- Each contribution profile may bring its own card rules (`ContributionProfile(card=...)`, rendered at the new
  `{profile card rules}` placeholder); a profile without them writes its card text by the `ml` profile's.
- Explore quotas take sets of venues, as in `quotas: {explore: {colt: 3, jmlr+icml: 5}}`: a set's papers are picked
  from all its venues together, like a topic's published papers, and each pick records its own venue. A venue
  belongs to one set at most. `paperglean daily --extra --quota explore.jmlr+icml=N` fills one set.
- The arXiv categories a reader lists may include `q-bio.GN`, `q-bio.QM` and `q-bio.BM` (any arXiv category code
  was already accepted); the example profile and the playbooks suggest them for genomics and biology topics.

- Six biology journals listed through PubMed: `natmeth` (Nature Methods), `natbiotech` (Nature Biotechnology),
  `natgenet` (Nature Genetics), `genomebiol` (Genome Biology), `cellsyst` (Cell Systems) and `natcomm` (Nature
  Communications), and the venue family `pubmed_journal` for any journal indexed in PubMed. They keep research
  articles only (`sources.<id>.dropped_types`) and skip records without an abstract; a PubMed search expression
  under `sources.<id>.query` narrows what is listed, and Nature Communications lists by default only records that
  mention ML or molecular-biology terms. `NCBI_API_KEY` is optional; NCBI is paced at 3 requests a second.
- A built-in bioRxiv feed, `biorxiv`, collects the first versions of new preprints from bioRxiv's API in the
  categories under `sources.biorxiv.categories` (default: bioinformatics, genomics, genetics, systems biology,
  biophysics, synthetic biology). A reader collects it only by listing it in `feeds` in `profile.yaml`; no default,
  template or example lists it, because its full text needs the reader's own AWS keys (below) and its bucket layout
  is not verified yet. A preprint whose journal version bioRxiv names
  is stored with that journal DOI and its bioRxiv DOI as `preprint_doi`.
- Full text comes through two routes. `ml` (arXiv first, as before) serves arXiv, ICLR, ICML, NeurIPS, COLT and
  JMLR; `ai4bio` (the published version first: the new `pmc` fetcher, then the publisher's PDF, then preprints)
  serves Nature Machine Intelligence, the PubMed journals and bioRxiv. Every venue and feed declares its route.
  `pmc` reads JATS XML from the PubMed Central open copy on AWS (else NCBI E-utilities), found by PMC ID or
  through NCBI's ID converter, converts it to Markdown, and adds the PDF of the same version for figure pages.
  `meta.json` records the `route` and `text_version` (published or preprint). On the `ai4bio` route a paper whose
  sources all found nothing is retried on later days until `fulltext.retry_days` (56) days after publication.
- A `biorxiv` full-text fetcher, third on the `ai4bio` route: it reads a preprint's JATS XML (and its PDF for figure
  pages) from bioRxiv's requester-pays S3 bucket with the reader's `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`
  (optional `AWS_SESSION_TOKEN`), billed to their account, by signed byte ranges and without boto3. It serves
  bioRxiv records and journal articles whose preprint is known, and fails at once without the keys. The bucket's
  layout is not verified yet; `MecaIndex` in `paperglean/papers/biorxiv.py` holds what depends on it.
- `paperglean mcp export` carries PubMed search, the `pmc` fetcher and both routes. The paper-server templates name
  `PAPER_FETCH_ORDER_ML`, `PAPER_FETCH_ORDER_AI4BIO` and `NCBI_API_KEY`, the deployment guide checks the `ai4bio`
  route on a journal article (`paper-server check <ref> --route ai4bio`), and the README describes the routes.
- Screening extraction decides by a paper's route, not by the name Nature Machine Intelligence, whether its body
  may open without an Introduction heading. On the `ai4bio` route it skips an abstract that the PDF split into
  pieces, front-page affiliations, licences and figure labels, ends the introduction at the first section heading,
  and reads a first Background section (BMC journals) as the introduction. Checked on 35 recent articles of the
  seven `ai4bio` journals, from PMC XML and, for 23 of them, the PDF.
- Records of the same paper from different sources are matched by DOI, arXiv ID, OpenReview ID or PMID, and by a
  preprint link (a PubMed `UpdateOf` entry or a bioRxiv record's journal DOI), besides the normalized title; the
  journal or conference record wins as before. When the rules point at two different stored papers, the record
  joins the one its DOI (else the next identifier) names and the other is left alone; ingest and feed statistics
  count `match_conflicts`. The database moves to schema version 8, which adds `papers.pmid`, `papers.pmcid` and
  `papers.preprint_doi` and the `xml` extraction method.
- Topic seeds accept `doi:<doi>` beside `arxiv:` and `title:`, resolved as `paperglean paper show doi:...` does
  (Semantic Scholar, then OpenAlex), so journal articles and bioRxiv preprints can seed a topic. `discover` proposes
  a DOI seed for a paper that has a DOI but no arXiv ID.
- PubMed search is built in: `pubmed` is a default search source, and `pmid:` and `pmcid:` refs and PubMed, PMC
  and bioRxiv URLs resolve in `paperglean paper show` and `fetch`. Listings show each paper's `pmid` and `pmcid`.

- The deep-read first message asks the explainer to end the explanation, after the Where to Go Next questions, with
  one short `**Card check:**` line only when it sees, while explaining, that the Card gets the paper's main claim
  wrong. It is told not to check the Card against the paper otherwise. The line stays out of the Takeaway, which the
  archiver files as the note's Summary.
- The first daily run after a topic is activated moves to it the Cards shown as **Other** that its Membership
  Model takes, as Membership does for unread papers, and those that are its own Seeds; no LLM is called. They show under the topic on the Cards
  page and in its summary, `discover` and the quality review stop counting them outside your topics, and a
  card's Why keeps the Screening's own topic and says where it was moved. Selection, coverage, Membership and
  the Interest model are unchanged. Each topic does this once: activating it again later moves nothing, and
  every topic a Screening named before the upgrade counts as activated already. The run's statistics list each
  topic it activated under `relabeled`, with the Cards it moved. The database moves to schema version 6, which
  adds `screenings.relabeled_topic` and `topic_activations`.

### Changed

- **Breaking:** `feeds` moves from `settings.yaml` to `profile.yaml`, and a reader receives exactly the feeds listed
  there: there is no default, so write `feeds: [arxiv]` to keep arXiv. `arxiv_categories` is required when `feeds`
  lists `arxiv` and refused otherwise, and a topic whose `interest` counts a feed that `feeds` does not list fails to
  load. `feeds` left in `settings.yaml` is refused with a message saying where it moved.
- **Breaking:** `quality_preferences` in `profile.yaml` is grouped by contribution profile:
  `quality_preferences: {ml: {prefer: [...], avoid: [...]}, ai4bio: {prefer: [...], avoid: [...]}}`. The prompt shows
  each offered profile's lists and the model applies only those of the profile it chose; a match outside them is
  dropped. The flat `prefer` and `avoid` lists are refused, and lists for a profile that screening does not offer stop
  screening (`paperglean check` names them). The `{quality_preferences.prefer, ...}` and
  `{quality_preferences.avoid, ...}` placeholders give way to `{quality_preferences: prefer and avoid for each
  offered profile}`.
- **Breaking:** the Quality calibration is fitted separately for each contribution profile, from the scores of that
  profile's papers only, since `ml` and `ai4bio` rate on different bars. A profile without scores keeps its composed
  Quality, and few scores move it little (the same `quality.calibration.prior_weight` shrinkage as before).
  `paperglean health` and the daily statistics report the fits under `calibration.profiles`.
- **Breaking:** every rubric's schema must require `summary.evidence`, the 1–5 sub-scores and the other fields
  PaperGlean reads. Plugin rubrics written for earlier versions (a model's total `quality.score`, or `problem` and
  `contribution` for the card text) are refused at registration instead of read under the new names.
- The database moves to schema version 9. A database holding Screenings from before 1.6.0 is refused, unchanged,
  with a message to set the reader up again; one without Screenings is upgraded and drops its stored calibration,
  which the next daily run fits again.
- `ContributionProfile` gains an optional `card` (plugin API version 2, below), and the rubric rules above apply to
  plugin rubrics.
- The screening prompt's heading "Evidence & Output Rules" is now "Input & Output Rules", and its 1–5 quality
  anchors are called ratings, so that "evidence" and "level" each have one meaning in the prompt.
- The plugin API is version 2. `@journal`, `@conference`, `@feed`, `VenueSpec` and `crossref_journal` need a
  `route` (`"ml"` or `"ai4bio"`): add `route="ml"` to an ML venue plugin, `route="ai4bio"` to a biology one.
  `openreview_venue` and `pmlr_venue` default to `ml` and `pubmed_journal` to `ai4bio`. `SourceRecord` and `Record`
  gain `pmid`, `pmcid` and `preprint_doi`; `@fetcher` takes an optional `version`, `FetchContext` gains `route` and
  `figures`, and `Document` gains `version` and `jats`.
- `fulltext.order` is replaced by `fulltext.ml` and `fulltext.ai4bio`; a `fulltext.order` left in a user's
  settings is rejected. `paperglean paper fetch` needs `--route ml|ai4bio`, and the deep-read message passes the
  Card's route. paper-server reads `PAPER_FETCH_ORDER_ML` and `PAPER_FETCH_ORDER_AI4BIO` instead of
  `PAPER_FETCH_ORDER`, and its `fetch` tool takes a required `route`.

- A Card's text is a **gist** and four parts, **Background**, **Idea**, **Result** and **Evidence** (above), written
  for an AI researcher outside the paper's subfield (`ml`) or moving into biology (`ai4bio`). Background says what
  the paper works on, how the existing approaches it sets itself against work and where they get stuck; Idea says
  what the paper does instead and why that removes the sticking point; Result gives the main result with one key
  number and what it changes. The gist is written last, from the four parts, and shown first: the gap, what the
  paper does about it and what that makes possible. The Cards page and the deep-read first message show the gist,
  then the four parts. The card JSON of `paperglean cards`, `deep-read list` and `/api/cards` names the fields
  `background`, `idea`, `result`, `evidence` and `gist` (`problem` and `contribution` before).
- The deep-read skills follow Paper Reading 8.2.0. The explainer writes the Takeaway last, as four short
  paragraphs: what the paper works on, how the approaches it sets itself against work and where they get stuck;
  what it does instead and why that removes the sticking point; the main result with its key number and what it
  changes; and how far to trust it. Background ends with how the approach the paper sets itself against works,
  Core Idea opens with the key idea in plain words, and Results gives two to four findings, each saying whether it
  is proved, measured or only argued. A soundness concern lowers the score only when it removes support from the
  main result itself; overstated wording is a caveat in the Assessment. SVG visuals follow their own guide
  (`references/visuals.md`). The archiver files the latest merged version of an idea card (`v3`, not a candidate
  such as `v3-B`) unless the user names the candidate.
- The Interest model is switched on for each topic separately. A topic's Slots draw Interest tiers once
  the Cards its own Slots picked have `interest.min_examples` engaged and not-engaged Cards and their
  own cross-validated AUC reaches `select.min_interest_auc`; other topics keep untiered picks, and a
  new topic starts without tiers. Scores still use every Card with feedback as neighbours, and a Card
  counts for the topic whose Slot picked it, whatever topic Screening named. Explore is still gated as
  a whole. The stored report adds `by_topic` (each topic's counts, AUC, whether it ranks and why not)
  and drops the Interest path's `validated`; `paperglean status` shows each topic under
  `interest_tiers.topics`, `paperglean health` names each topic that does not rank and why, and the
  map's Topic view says whether that Topic ranks by Interest.
- **Breaking:** each active topic sets its own Interest cards a day under `interest` in `profile.yaml`: a
  count per daily feed, and the published papers it wants with the conferences and journals to pick them
  from, as in `interest: {arxiv: 1, published: {count: 3, venues: [iclr, icml, neurips]}}`. The published
  papers are picked from all the listed venues together, by the same coverage and pre-read quality as
  before, with no share per venue, so one venue may supply all of them on a day. Feed and published counts
  do not fill each other's shortfall. `quotas.interest` and a topic's `quota` are gone: a profile that
  still has them, or an active topic without `interest` while the Interest path is on, fails to load with
  a message giving the new form. To keep a day's volume, give each topic its feed counts as before and,
  as its published count, the sum of its old conference and journal quotas, listing those venues.
- A topic's published papers fill one queue, `interest.published/<topic_id>`, in run statistics and
  Screenings (`interest.<venue>/<topic_id>` before); each pick records its paper's venue in
  `selection.venue`, and `paperglean health` still reports by venue. Within that queue a journal's
  `select.venue_quality` now decides how its papers compare with the conferences' edition percentiles.
- `paperglean daily --extra --quota` takes `interest.published=N` (from each topic's own venues, for
  every active topic that lists published venues, even with a published count of 0) or
  `interest.<feed id>=N`; an Interest round for one conference or journal is refused. Explore rounds
  are unchanged (`explore.<venue>=N`).
- `published` is reserved and cannot be a plugin's venue id.
- The Cards page is at `/card`, beside `/map`. `/` keeps the address for a reader's intro page and sends the
  reader to Cards for now, with the same date or unread view; `paperglean web` prints and opens `/card`.
- The map names the cut of its top rows, as in **High Quality (Top 30%)**. In a Topic the three rows are a
  choice, as on Explore: **High Quality** or **High Interest** shows only the Members of that group, with the
  Cards; the group's own Cards wear a frame in the row's colour (gold for High Quality, purple for High
  Interest) and every Card keeps its read or unread colour. **All Members** shows them all again. The layout
  does not move.
- A Topic's map draws a line only from a covered Member to the Card that covers it, so a Member without a line
  is not covered yet. An uncovered Member keeps its place at its true distance from its nearest Card, and a
  Card's "covers" counts only covered Members. Each line in `/api/map/topic` says whether it is `covered`
  (instead of its `coverage`), and each Member whether it is `high_quality` or `high_interest`.
- Explore's **Quality share** is now **High Quality probability**, the name of what it measures: the chance
  that one of a Cluster's papers is in the top 30% by Quality percentile, from its ICLR, ICML and NeurIPS
  papers. The value is unchanged; the map's API calls it `quality_probability`.

### Removed

- The `ai4science` plugin example (`paperglean/resources/plugins/ai4science.py`): the built-in `ai4bio` profile
  covers biology, and papers from other sciences are screened under `ml`. A copy in `user/shared/plugins/` still
  registers as a plugin profile, but its card text follows the `ml` card rules.
- The compatibility paths for data and plugin rubrics from earlier versions: the old card text names, the model's
  total `quality.score`, and the stored calibration's single fit are no longer read.

- The optional plugin `paperglean/resources/plugins/pubmed_search.py`: PubMed search is built in. Delete a copy in
  `user/shared/plugins/`, which would now fail to load because the name `pubmed` is taken.

## [1.5.1] - 2026-12-09

### Added

- The local web page has a **Map** tab for Interest Topics and Explore Clusters. Its covered set is every
  Card of the coverage window (`select.window_days`), the set selection uses; read Cards are drawn dark and
  unread ones light. Each Topic, and Explore, shows three Coverage rows (a paper is covered when a Card
  reaches the similarity cap tau for it): All Members, High Quality (Quality percentile in the top 30% of
  the Topic, or of the venue on Explore) and High Interest (the same by Interest, also while Interest ranking
  is off). The top 30% is a cut by score, so papers tied at the cut all count. A Topic opens as a tree: its Cards joined by their minimum spanning tree from the medoid of
  its own Cards, and every Member and Seed hung from its nearest own Card, or from a Card that covers it (a Card
  from another Topic or Explore appears only then, framed), each line as dark as its similarity over tau.
  Each line is drawn at its true cosine distance at one scale, laid out by repulsion between rods of fixed
  length, then rods are turned until no glyphs overlap on the canvas the map opens at (720×520) where they
  fit; the distance between two points without a line means nothing. Dragging a paper turns it around
  the Card it hangs from (a root moves its whole tree), and **Restore layout** puts the computed layout
  back. Members are sized by Quality percentile and filled to their Interest (hollow while Interest is only
  its prior). An Explore Cluster shows Interest as its pie, its Quality share (of its ICLR, ICML and NeurIPS
  papers, the share in the top 30% by Quality percentile) as its area, and as a blue arc the covered share
  chosen by clicking one of the three Explore rows, drawn in that row's colour; a Cluster's rows count the
  top rows' groups restricted to the Cluster, so they add up to the top rows. Selecting a Card in a Topic lets
  the reader rate its Interest and Quality and write a note, as on the Cards page, with the Interest model's
  and the LLM screening's values shown where they have not rated. Explanations open in an in-page tooltip on
  hover, focus or click. Clusters switch between the
  stress-MDS map of their centroids and a principles plot (Quality share across, Interest up). Card links
  open the corresponding Topic or Cluster, Cards and Map keep each other's filter and date, and the two pages
  share one header and cross-fade between each other where the browser supports view transitions.
- `paperglean health` prints one report: `attention` lists actionable problems with what to do (a high
  Interest or Explore rejection rate and its main reason, Membership Model flags, a path that does not
  rank by Interest and why, no low Quality ratings for a `tau_q` suggestion, rejection hotspots);
  `topics` and `quality` hold what `gate-status` and `quality-review` printed; `selection` reports, over
  `select.window_days`, each path's and venue's pass rate, rejections by reason and tries per card,
  draws and cards per Interest tier, distinct research-map clusters per card, the novelty-fallback rate
  and how well pre-read quality agreed with Quality by venue; `rejections` lists the clusters with two
  or more rejections, with titles.
- Lowering `tau_q` now takes effect on recent rejections: each daily or extra run decides the papers
  rejected for low Quality within `select.window_days` again with the current floor, quality settings
  and calibration, and publishes those that pass as cards under their original dates. Negative-constraint
  rejections stay rejected, and raising the floor never removes a card. Runs record it under `regated`.
- `select.venue_quality` sets the pre-read quality of a venue without decisions or ratings: the
  percentile among accepted ICLR, ICML and NeurIPS papers that a typical paper of the venue matches.
  Bundled defaults: JMLR 0.85, Nature Machine Intelligence 0.9, the arXiv feed 0.3 (a typical
  unreviewed preprint sits near the 30th percentile of those accepted papers; feed ids are accepted like
  venue ids), any other venue (COLT, plugin venues) 0.5. It never changes the ranking of a conference with decisions or ratings, and within one
  slot it does not change which paper is picked; it changes the pre-read quality shown on cards.
- `decision_overrides` accepts journal venue ids and venue-level keys (`iclr`, `jmlr`) as well as
  editions (`iclr-2026`, `jmlr-2026`); an edition's labels replace the same labels of its venue. A
  journal record is mapped by its own year.

### Changed

- Pre-read quality is the paper's percentile within its venue edition in the pool, ranked by decision
  first (oral, then spotlight, then everything else) and then reviewer rating. Each decision band spans
  its share of the edition, and ratings spread papers inside it by mid-rank; an unrated paper takes its
  band's midpoint. A NeurIPS 2026 oral now has at least 0.986 and an ICML 2026 poster 0.458 (before:
  ratings blended 70/30 with fixed tier values, 0.125 for an unrated poster). Venues without decisions
  or ratings use `select.venue_quality` instead of 0.5.
- Explore admits a conference paper when its edition percentile reaches `select.explore_min_percentile`
  (default 0.9) instead of when it is an oral, spotlight or untiered paper, so the top-rated posters
  now qualify (on the 2026 pool: ICLR 224 → 498 papers, NeurIPS 404 → 767, ICML 536 unchanged).
  Journals and conferences without decisions or ratings (COLT) stay fully eligible.
- Each pick ranks its drawn window's candidates by coverage gain (or novelty, when nothing gains) and by
  pre-read quality, and weighs the two ranks with `select.quality_weight`, instead of weighing the gain
  divided by the largest gain in the universe against the absolute pre-read quality. λ 0.5 now trades
  diversity and quality about evenly on both paths: before, pre-read quality barely moved Explore picks,
  whose candidates all sit near the top of their editions, and outweighed diversity on the Interest path.
  A window whose papers share one pre-read quality, such as a journal Slot, is decided by coverage.
  Diversity and quality modes keep their order. Each pick records `diversity_rank` and `quality_rank`, and
  its `score` is the rank-based score.
- The card page names the selection values apart from the reader's ratings: **Interest** stays on 1–5 and is
  marked "prior" while less than one Card's worth of feedback is near the paper; pre-read quality is shown as
  **Quality percentile** (q × 100, calibrated against accepted ICLR, ICML and NeurIPS papers); diversity as
  **Coverage gain**; the Screening's score stays **Quality**. A card's "why" panel shows the current pick
  rule, `(1 − λ) × Coverage gain rank + λ × Quality percentile rank` within the drawn window. Cards carry
  `interest_prior`. Stored keys and settings are unchanged.

### Deprecated

- `paperglean gate-status` and `paperglean quality-review` print a notice on stderr pointing to
  `paperglean health` and keep their output for one more release.

## [1.5.0] - 2026-12-08

### Fixed

- `--user` applies throughout the selected command, including where daily runs write their Interest
  report. Scheduled runs use the reader named in the systemd or launchd configuration.

### Changed

- Conference and journal ingestion reuse recent listings across readers in `user/shared/venues.sqlite3`.
  Use `paperglean ingest <id> --refresh` to fetch the selected edition or journal window again. The cache
  fills on the next full ingest. Daily feeds such as arXiv still fetch separately for each reader.
- Screening rates on a re-anchored scale. The `ml` profile's calibration line now reads: against papers
  accepted at top ML venues, 3 is a typical accepted paper, 4 clearly stronger than typical (about the
  top quarter), 5 among the best few percent, and 1–2 below what such venues accept; the bundled
  AI4Science profile says the same against its field's top journals. The earlier line made 4 "a solid
  contribution at a top ML venue", which nearly every paper in a pool of conference papers is, so
  ratings fell on 3 and 4. This has not been measured with a model yet. Papers screened from now on
  get lower ratings than before and are not comparable with earlier screenings; a `tau_q` of 3 may now
  hide typical papers with minor soundness concerns (Quality 2.5), so review it with `paperglean
  quality-review` after re-screening. If you copied `ai4science.py` into `user/shared/plugins/`, copy
  it again so both profiles rate on the same scale.
- Interest and Explore share one pick loop. Slots take turns screening one paper at a time, and each
  passed Card immediately covers similar papers for both paths. Selection balances diversity and
  pre-read quality by default, with `select.mode` and `select.quality_weight` controlling the balance.
  The shared coverage window defaults to 14 days. `select.tau_percentile` replaces the fixed `select.tau`.
  Interest tiers use nested windows from the top of each Slot's ranking. Low opens the full Slot,
  and an exhausted window widens. Set their reach, draw probabilities and minimum spacing with
  `select.tier_reach`, `select.tier_draws` and `select.tier_step`. The disjoint `tier_sizes`,
  `tier_shares` and `min_tier_size` settings load with retirement warnings.
- One Interest model estimates engagement from similar Cards on either path, with separate validation
  for Interest and Explore. Read-only feedback counts as a weak negative on both. `data/interest.json`
  now stores the validation report, and `paperglean status` shows both AUCs and ranking gates.
  Explore Cards now carry `why.method: coverage` with the pick's scores and nearest covered Card.
  `paperglean gate-status` reports coverage picks by Cluster kind and tier alongside earlier methods.
  The old Explore recency and posterior settings load with retirement warnings.
- The Interest path reads first and selects afterwards. Each topic's papers (its *Members*) are
  decided by its seeds alone: a Membership Model trained on the seeds against random pool papers,
  with no reader feedback; a paper is a Member at probability 0.5 or more. A paper several topics
  accept belongs, once read, to the topic its screening placed it under, and otherwise to the topic
  that scores it highest. Every daily run screens unread Members slot by slot (each slot takes as
  many turns per round as its quota, emptiest Reserves first, newest papers first within a slot), up
  to `read.max_per_run` (default 50) per run, with no quality gate, and keeps them in the topic's
  *Reserve* (a new table; the database upgrades itself). Each Interest slot then takes its cards from
  the Reserve, one at a time, by the product of three attributes of each paper: Diversity (halved for
  each card the reader already had with the paper's Diversity label), Quality (the screening score,
  1-5) and Interest (what the reader engages with), weighted by the new `select` settings. Papers with
  a negative-constraint hit or Quality under `tau_q` are kept but never shown. A slot with nothing
  eligible stays empty, and `paperglean status` says why (`topics`). Until the Diversity and Interest
  modules land, every paper is unlabelled and equally interesting, so Quality alone orders the cards.
- `read.max_per_run` defaults to 50 (was 40). Every Member is read once; this number is how many a
  run reads, over all topics. A smaller number costs fewer tokens per run, but fills the Reserves
  more slowly, and Diversity is less accurate until a topic is fully read.
- The ranking gate is gone. `gate` settings (and a topic's `gate` block) now tune the Membership
  Model only (`C`, `n_background`, `w_seed`); `w_pos`, `w_neg`, `w_deep` and `w_mismatch` were
  removed and are reported as errors when set. `paperglean gate-status` shows each topic's seeds,
  background, Member count, seed recovery and screening agreement; it no longer reports feedback
  examples or `explicit_auc`. `try_factor` applies to Explore slots only. Interest cards no longer
  count as *adjacent*: membership, not the screening's topic, decides whose card a paper is.
- Explore excludes the topics' Members and asks the Membership Models which research-map clusters
  the topics cover; its screening and quality gate are unchanged. It no longer skips the core
  clusters (20% or more of their papers fit a topic): it draws their non-Member papers too. Before,
  a paper in a core cluster that no topic accepted was read by neither path. An
  Explore card's `why.cluster.map_kind` says whether its cluster is core, adjacent or far (null on
  older cards; `why.cluster.kind` is the prior it was drawn with, `adjacent` for core clusters), and
  the card page says when it came from a core cluster. `paperglean gate-status` adds
  `explore_hit_rate.cluster.core`; `cluster.adjacent` and `cluster.far` now count by the cluster's own
  kind, and cards picked before it was recorded by their draw as before. An Explore card's topic fit
  (`interest` on the card, the gate AUC in `gate-status`) is now the best membership probability.
- Explore chooses clusters by interest tier instead of by near-or-far arms. A cluster's interest is
  the mean of its posterior on engaging with a card from it (the prior from how near it lies to the
  topics, updated by feedback as before); it replaces the Thompson draw. Each Explore queue ranks the
  clusters it can draw from by interest and cuts them into tiers: the top 10% are high, the next 20%
  medium, the rest low (`discovery.tier_sizes`). Each pick draws a tier with shares 50% / 30% / 20%
  (`discovery.tier_shares`); a tier with no cluster left passes the pick to the nearest tier that has
  one, medium to high first. A cluster in a higher tier is always likelier to be drawn: settings
  whose share-to-size ratio does not fall from high to low are rejected, and with few clusters the
  tier sizes are adjusted to keep the order. Within a tier, a cluster's weight halves for each
  Explore card it gave in the last 14 days, the run date included, and for each pick from it earlier
  in the same run (`discovery.recency_discount`, `discovery.recency_days`), so the same clusters no
  longer come back day after day. The rule that a cluster gives at most one Explore card a day is
  gone: a venue with a large quota can take several papers from a cluster it ranks high, each
  repeat discounted, and a queue with no eligible paper left stays short. Feedback can now move a
  cluster into any tier, wherever it lies on the map. While the Interest path is on, the feedback on
  the Interest cards that fall in a cluster counts toward its interest for at most four cards in all,
  whatever the cluster's kind, so the clusters nearest your topics no longer sit at their prior below
  far clusters with one liked card; a cluster's Explore cards count in full and can move it down a
  tier, and only Explore cards reach the neighbouring clusters of an area. With the Interest path
  off, every card counts in full, as before.
  `discovery.adjacent_share` and `discovery.core_share` no longer have an effect: a settings file
  that sets them still loads, and `paperglean check` names `discovery.tier_shares` instead. An
  Explore card's `why.cluster` adds `tier`, `interest`, `recent_cards`, `recent_days` and
  `run_picks` (null on older cards); the card page shows the tier and the cluster's recent cards, and `paperglean
  gate-status` adds hit rates by tier (`explore_hit_rate.cluster.tier`).
- Cards that Select took carry `why.method: select`, their score and factors (`why.select`) and
  their Diversity label with how many cards with it came before (`diversity`).

### Added

- `paperglean status` shows how far the topics are from fully read: each active topic's unread
  Members (`topics.<id>.unread`), counted as the next run's read stage would count them, and how
  many runs reading them all takes at the current `read.max_per_run`, assuming no new Members
  arrive (`reading`). It uses the Membership Models the last run stored; it calls no LLM and no
  network.
- `paperglean deep-read score <ref> <1-5>` records the quality score a deep read ended with
  (`--by reader` for the reader's own, `--reason` for its reason). The deep-read first message tells
  the conversation to record its score and every change to it. A later score replaces the earlier
  one; the agent's score never replaces one the reader gave. Database schema version 4 adds the
  `deep_read_scores` and `quality_calibration` tables.
- Quality is calibrated to the reader's own scores: the Quality rating on a card and, counting twice
  as much, the deep-read score. Each daily run refits a monotone correction of the composed value,
  shrunk toward no change (`quality.calibration`), so a handful of scores moves Quality only a
  little. `paperglean quality-review` reports it under `calibration`.
- Interest, the smallest of the three weights Select multiplies, is a model of which papers you
  engage with, trained on the Interest cards you read: a card rated 4-5 or deep-marked is a
  positive, one only marked read a weak negative, one rated 1-2 a negative (`interest.weights`).
  It learns what you prefer among papers of one topic, scores every paper with a vector before it
  is read, and never decides which papers belong to a topic. Until you have
  `interest.min_examples` (10) cards of each outcome every paper gets the same value.
  `paperglean status` reports its examples, training time and cross-validated AUC under
  `interest`.
- Diversity labels: each screened paper of a topic gets one English sentence stating the insight of its
  main claim (`diversity` settings). A topic's first label table comes from one call over its newest papers;
  later papers are assigned against the stored table and never relabelled. Weekly upkeep only merges labels
  that state the same insight, and a weekly audit labels a sample again and reports the share that agrees.
  Select uses the labels to spread a topic's cards. `paperglean labels list|audit` shows them; `paperglean
  status` shows the last audit under `diversity_labels`.
- `paperglean daily --extra --quota <interest|explore>.<venue>=N` adds a round of cards from one
  venue only, without editing the profile: N Interest cards for each active topic (or for one topic
  with `--topic <topic_id>`), or N Explore cards. It runs after today's daily run has succeeded.

- `paperglean gate-status` reports each topic's seed recovery: every seed is left out in turn and
  ranked among all embedded papers, screened or not (`seed_median_rank`, `seed_recall_at_50`). It
  also reports how often screening placed the topic's read Members elsewhere (`screened`,
  `mismatch_rate`) and an
  `attention` list (`seeds_poorly_recovered`, `screening_often_disagrees`) for topics that need more
  seeds, a narrower description or a split. Older gate reports show these as empty until the next
  daily run.
- `paperglean discover` proposes topics from the cards you rated Interest 4-5, or marked for deep
  reading, that screening placed outside your topics. One LLM call, cached in
  `user/<user_id>/data/topic-themes.json` until those cards or your topics change, drafts English
  themes: a new topic, an uncovered part of a topic, or a broadening of one. Each theme shows how
  tight it is, what a gate trained on its cards would bring (pool matches, recent feed papers, seed
  candidates) and which topics already reach it. `--no-llm` skips the call and groups by embedding
  similarity. The report also lists topics whose gate needs attention (`topic_health`).

- `paperglean paper fetch` writes `outline.json` beside `paper.md` and prints the review status and
  the paper's outline: each section's id (its number, such as `3` or `B.1`, else a short name), kind
  (`front`, `main`, `back`, `references` or `appendix`), line range in `paper.md` and size, and the
  line ranges of the main text. `--sections <id>...` prints chosen sections (ids, ranges such as
  `2..5`, or `main`), reading the copy already in `--out DIR` when there is one.

### Changed

- The screening rubric rates `originality` and `significance` from 1 to 5, each level with its own
  anchor, instead of high, medium or low with "when torn, choose the lower", and the model no longer
  computes a total score. It lists the researcher's preferences the paper matches in
  `quality.preferences` instead of adding or taking a point inside the total. Quality is composed in
  code (`paperglean/quality/`): the mean of the two ratings, 0.5 off for minor soundness concerns or
  a presentation that prevents understanding, 0.5 on or off for a preference match, capped at 2 for
  major soundness concerns; the weights and points are the new `quality` settings section. Screenings
  stored before keep their old score as their Quality. Contribution profiles from plugins need no
  change; a plugin rubric that still asks for `quality.score` keeps working with that score
  (docs/rubrics.md).
- `tau_q` is a floor on the 1-5 Quality and accepts half points such as 3.5. Cards show Quality with
  one decimal and the sub-scores it was composed from.
- Deep reads use the project skills `paperglean-explainer` and `paperglean-archiver`, which replace
  `paperglean-deep-read` and `paperglean-archive`; update `deep_read` settings that name the old
  skills. The archiver files each paper under one topic from the user's `profile.yaml` (a new topic
  it proposes is added unfollowed, `active: false`, once the user accepts it), writes the Markdown
  note to `user/<user_id>/archive/` itself, named from the paper title, and also files the paper in
  the user's own Notion workspace when `user/<user_id>/notion.json` exists.
- An Interest card that screening places under another topic, or outside your topics, is now an
  *adjacent* card: it is still shown, with an "Adjacent" tag ("相邻" in Chinese) and the queue it
  came from, but it no longer uses up the quota of the topic whose queue picked it, so that topic
  keeps looking for on-topic papers. A topic stops once it has its quota of on-topic cards or, in
  that round, as many adjacent cards as its quota, so it shows at most twice its quota per venue in
  a round; `try_factor` still caps how many papers it screens. `paperglean cards` adds
  `why.screening.adjacent`, `queue_topic_id` and `queue_topic`; `runs.stats_json` records `adjacent`
  per queue slot, and `paperglean status` counts a slot as filled only by its on-topic cards.
- Explore sorts research-map clusters by how many of their papers your trained topic gates score at
  0.5 or more: clusters at 20% or more are core, clusters with at least the map-wide share are
  adjacent, and the rest are far. Without trained gates the earlier rule (clusters holding seeds,
  and their areas) still applies. Explore cards show that share.
- Explore learns from deep marks (as likes), and feedback on one cluster also reaches the other
  Explore clusters in its area, at half weight and never for more than four cards' worth. An opt-in
  `discovery.passed_over_weight` (default 0, off; try 0.5) also counts a card you marked read
  without rating or deep-marking it as a partial miss for its cluster; it is off because an
  unmarked card is not a dislike unless you mark everything you like. `paperglean gate-status`
  Explore hit rates and the Explore gate AUC count the same signals.
- `paperglean discover`: `emerging` now lists themes instead of research-map clusters,
  `central_papers` is replaced by each theme's `preview.seed_candidates`, and `other_liked` is a flat
  list of cards. The card page's Discovery list shows the themes, or unnamed embedding groups until
  `discover` names them. The daily run no longer labels emerging clusters, only the clusters behind
  the day's cards.
- The agent-facing CLI is smaller. Scripts and notes that use the old forms must switch:
  - `paperglean ingest venue|journal|feed <id>` is now `paperglean ingest <id>`; the id tells which
    kind it is. `--year` applies only to a conference and `--since` only to a journal or feed; the
    wrong one is an error.
  - `paperglean ingest list` is gone; `paperglean status` reports the same list under
    `ingested_sources`.
  - `cards`, `deep-read list`, `discover` and `quality-review` always print JSON, and their
    `--json` option is gone, as is their plain-text output.
  - `paperglean schedule status` is gone; `paperglean check` reports whether the schedule is
    registered, with its time and time zone.
- `AGENTS.md` splits the CLI table into daily commands and setup and maintenance commands.
- The paper-server `fetch` tool reads a paper by section instead of by character offset. A call with
  `sections=["main"]` returns the summary (now with venue, decision and review status), the outline,
  and the main text from the front matter on, as far as it fits; a call without sections returns the
  same summary and outline with only the front matter and introduction, to choose what to read.
  Later calls pass outline ids, ranges, parts of a long section (`B.2#2`) or `next_sections`. Every
  result stays under about 40,000 characters, cut at section boundaries, and `next_sections` names
  what is left; the reference list comes only when asked for. The `offset` and `max_chars` arguments
  are gone, so clients and skills that pass them must switch to `sections`; re-export paper-server
  (`paperglean mcp export`) to deploy it. The exported project now also depends on `markdown-it-py`.
- Screening, `paper fetch` and the paper-server `fetch` tool find a paper's sections with one shared
  parser (`paperglean/papers/sections.py`). What screening sends to the LLM is unchanged except for
  papers that number all-caps headings with Roman numerals (`I. INTRODUCTION`, `II. METHOD`): their
  `I.` heading was taken for a running author line and dropped, so the introduction was missed; it is
  now a section heading.
- The deep-read skill reads `paper.md` by outline line range (main text, at most two appendix parts,
  at most one result from a cited paper when a core check needs it), takes the review status from
  `paper fetch`, computes toy numbers with the Python standard library only, and writes display math
  with each `$$` on its own line. Its score follows Paper Explainer's recalibration: a solid paper
  with medium originality and significance scores 4, a 5 needs no soundness deduction, scope limits
  normal for the contribution type bear on significance rather than soundness, and a reason names the
  deciding point instead of choosing the lower score when torn.
- PaperGlean runs on Python 3.12 only (`requires-python = "==3.12.*"`), the version `uv sync`
  installs; CI tests it on Linux and macOS and no longer tests 3.13 to 3.15. Nothing changes for
  setups made with `uv sync`; an environment built with `uv sync --python 3.13` or later needs
  `uv sync` again.
- The deep-read explanation adds an `**Authors:**` header line after `**Paper:**`, reads the
  appendix only where the main text points, views at most three figures, and names in the score
  reason any part the score depends on that it could not read. `deep-read archive` requires the
  `**Authors:**` line, so a deep-read conversation started before this change needs a new complete
  explanation before it can be archived; notes already archived are unaffected.
- The deep-read explanation aims at quick understanding. It reads only what understanding and a
  few core checks on the main claim need (at most two appendix parts), and lets the paper's
  difficulty set its length instead of a word target. `## Evidence` and `## What Is Established`
  become `## Results` (how to read the main result) and `## Assessment` (importance and evidence
  verdicts, at most three caveats, what would make the claim fail, and the score line). The full
  evidence audit runs only when asked in a follow-up. `deep-read archive` requires the new
  headings, so a deep-read conversation started before this change needs a new complete
  explanation before it can be archived; notes already archived are unaffected.

### Removed

- `paperglean labels`, the `diversity` and `read` settings (`read.max_per_run`), and
  `select.diversity_step`, `select.quality_range` and `select.interest_range`: the Interest loop
  needs no Diversity labels and reads nothing ahead. `paperglean check` names these keys when a
  settings file still sets them. `paperglean status` no longer reports `reading` or
  `diversity_labels`. A run's `attributes.diversity` statistics stay, always skipped with no calls.
- `paperglean deep-read archive`: the archive skill writes the Markdown note itself.
- `Attribute.estimate` and `ReadCandidate.estimates`, the values estimated before reading for an
  ordering that was never built. The read stage no longer calls `estimate`; an attribute module that
  still defines it keeps working, and the method is ignored.

## [1.0.0] - 2026-11-28

First public release. PaperGlean's sources, providers and screening rubric become plugins, and the
plugin API is versioned (`API_VERSION` 1) and kept backward compatible from here on.

### Added

- `deep_read.explain_skill` and `deep_read.archive_skill` settings choose, per user, the skills a
  deep-read conversation is told to use (default: the project skills); the first message now also
  names the archive skill, and `paperglean check` reports both.
- Plugins can be installed as Python packages through the `paperglean.plugins` entry-point group
  (`paper_server.plugins` for the exported paper-server), in addition to files in
  `user/shared/plugins/`.
- Plugins declare the environment variables they need with `env=` and read them from `ctx.env`;
  `paperglean check` lists every plugin with its origin and what it registered, and warns about
  declared variables that are not set.
- `paperglean.plugin.API_VERSION` (1) and a compatibility promise for the plugin API, guarded by a
  contract test.
- `paperglean.testing`: run venues, feeds, fetchers and search sources offline with canned HTTP
  responses.
- Daily feeds as a plugin kind (`@feed`), with arXiv as the built-in feed; the `feeds` setting
  (default `[arxiv]`) chooses which feeds the daily run collects, and
  `paperglean ingest feed <id> [--since] [--limit] [--dry-run]` tries or backfills one.
- Search sources as plugins (`@search_source`) for `paperglean paper search` and the paper-server
  `search` tool. `search.sources` in settings (paper-server: `PAPER_SEARCH_SOURCES`) chooses which
  are offered, the first being the default, as `fulltext.order` does for full-text fetchers.
- OpenAlex as a built-in search source (`openalex`), `openalex:<W id>` refs and openalex.org URLs,
  and OpenAlex as a fallback when resolving `doi:` and `title:` refs.
- Embedding providers as plugins (`@embedding_provider`), `embedding.dimensions`, per-provider
  `embedding.options`, and `EMBED_BASE_URL` for a relay of the Gemini API.
- An LLM backend registry (`llm.backend`, `llm.options.<backend>`, `@llm_backend`). The built-in
  backend is the OpenAI Responses API; an OpenAI-compatible Chat Completions backend ships as an
  example plugin.
- Screening rubrics and contribution profiles (`screening.rubric`, `screening.profiles`,
  `register_rubric`, `register_profile`).
- Example plugins for every extension point under `paperglean/resources/plugins/`, and guides in
  `docs/plugins.md`, `docs/embedding-providers.md`, `docs/llm-backends.md` and `docs/rubrics.md`.
- Versioned database schema migrations: a database carries a schema version and upgrades
  automatically when opened; an upgrade that has to rebuild tables first saves a
  `paperglean.sqlite3.v<N>.bak` backup, and PaperGlean refuses to open a database written by a
  newer version. See `docs/development/database.md`.
- Support for Python 3.13 and 3.14 alongside 3.12.
- Continuous integration on Linux and macOS for every supported Python version, running Ruff and
  the offline test suite.
- Contributor guide, security policy, issue and pull-request templates, and this changelog.
- Package metadata (project URLs, keywords and classifiers).

### Changed

- PaperGlean supports Python 3.12 and newer without an upper limit (it stopped at 3.14);
  `uv sync` still installs 3.12 by default. CI also tests Python 3.15, without blocking merges.
  `liteparse` may be any 2.x from 2.19 (locked at 2.21.4).
- Cluster labels are always written in English, like topic names; `output_language` now changes
  only card text and deep reads. Schema version 2 clears labels written in Chinese, so the next
  daily run or `paperglean discover` names those clusters again in English.
- A 429 or 5xx without `Retry-After` now holds each service for its own cooldown instead of
  60 seconds for all: Semantic Scholar, OpenReview and journal hosts 5 s, OpenAlex 2 s, arXiv
  still 60 s (plugin services: 60 s); a 429 with `RateLimit-Reset` waits for the window to reset.
  Semantic Scholar throttles keyed requests too and sends no `Retry-After`, so a search used to
  stall for a minute per 429.
- Deep-read archives keep the explanation verbatim and add `## Discussion notes` (Correction,
  Insight and Score items) and an optional `## Idea card`, instead of a distilled note.
  `paperglean deep-read archive` checks the layout, records the explanation's version,
  classification, profile, research-area `topic`, final `score`, `status` (the idea card's verdict
  or `Read`), `idea` and Takeaway `summary` in the frontmatter, keeps the PaperGlean topic as
  `paperglean_topic`, and refuses to overwrite an existing note without `--replace`.
- The deep-read skill re-checks the main numbers before scoring, rates from the audited evidence
  rather than the paper's framing or the card, anchors each score value, and adds the cross-type
  ML checks and the AI4Science claim discipline.
- AI4Science is no longer part of the built-in screening prompt, which now targets machine
  learning. To keep screening AI4Science papers as before, copy
  `paperglean/resources/plugins/ai4science.py` to `user/shared/plugins/` and add
  `screening: {profiles: [ai4science]}` to your settings; the prompt and schema are then identical
  to the previous ones. Stored screenings are unaffected.
- Daily run statistics record each feed under `feeds.<id>`; arXiv's former top-level `arxiv` entry
  is now `feeds.arxiv`, and older runs are still read. `paperglean status` and the card page report
  `feed_errors`.
- `arxiv_window_days` applies to every feed. `quotas.explore` rejects feeds with an explicit
  message, and `sources.arxiv` is rejected in favour of `arxiv_categories`.
- `paperglean check` tests the LLM endpoint with a structured call through the configured backend,
  and replaces the `Venues` line with one line per plugin.
- `paperglean paper search` validates its source against `search.sources`; an unknown or disabled
  source is reported with the enabled ones and how to enable it.
- The paper-server MCP instructions and tool descriptions are generated from the configured search
  sources and full-text chain, describe every parameter, and say how to page through full text;
  `fetch`'s `via` is a list of registered fetcher names.
- Unknown keys under `embedding` in `settings.yaml` are rejected instead of ignored.
- `oneoff/venue_quotas.py` only renames generic journal and conference queues; the `screenings`
  rebuild and card-number repair it used to do are automatic.
- `paperglean daily --force` on a day whose quotas are already filled says so and points to
  `--extra`; it still screens nothing new.
- `quality-review --json` adds `agreement.by_profile`, and `cards.schema.json` accepts any
  non-empty classification.
- `paperglean check` warns about keys in `settings.yaml` that PaperGlean ignores (unknown
  top-level keys, and unknown keys under `llm`, `llm.reasoning` and `web`), naming the key and the
  known keys. Such files still load.
- "contains unknown parameters" messages list several unknown keys in sorted order.
- Card references in the paper tools open the database read-only and refuse a database written by
  a newer PaperGlean with the usual upgrade message.
- For developers: the daily run is split into named stages with typed run statistics
  (`docs/development/pipeline.md`; stored statistics are unchanged); all SQL lives in a query
  layer under `paperglean/store/`, and a test keeps it there; settings sections are declared by
  the code that uses them, and `settings.embedding`, `settings.llm` and `settings.screening` are
  typed objects (`docs/development/settings.md`).

### Removed

- PubMed from core: the `pubmed` search source, `pmid:` refs and PubMed URLs, NCBI pacing and
  `NCBI_API_KEY` (ignored if left in `.env`). PubMed search ships as the optional plugin
  `paperglean/resources/plugins/pubmed_search.py`; list `pubmed` in `search.sources` to use it.

### Fixed

- A daily or extra run that was killed is closed as interrupted the next time any run starts;
  before, a killed `--extra` round stayed `running` forever.
- A same-day run whose stored statistics lack usable queue counters no longer stops the next daily
  run with a `KeyError`.
- Changing the embedding provider, model, dimensions or Gemini `task_type` no longer mixes vectors
  or carries research-map clusters across models; `paperglean check` and the daily run report how
  many papers will be re-embedded.
- A plugin that fails to import no longer leaves behind what it registered before the error.
- The card server loads plugins before reading settings, so settings that name a plugin venue or
  fetcher no longer stop it from starting.

## [0.1.0]

First version.

### Added

- Daily arXiv ingest into a local per-user SQLite paper pool, with on-request ingest of accepted
  papers from ICLR, ICML, NeurIPS and COLT (latest five editions) and from JMLR and Nature Machine
  Intelligence.
- Interest topics trained from seed papers and ratings, an Explore queue drawn from a weekly
  research map, and per-venue quotas for both.
- Screening from the outline, introduction and conclusion of the full text, with an LLM gist,
  Problem / Idea / Contribution breakdown and a 1–5 quality score.
- A local card page with Read, Interest, Quality, notes and Deep read marks, explanations of each
  recommendation, and extra rounds on demand.
- Deep-reading conversations with a coding agent and Markdown archives of them.
- Paper tools (`paperglean paper search|show|citations|references|similar|fetch`) over arXiv,
  OpenReview, Semantic Scholar and PubMed, exportable as a standalone MCP server.
- Venue and full-text fetcher plugins loaded from `user/shared/plugins/`.
- Multiple users per installation and daily scheduling with systemd or launchd.
