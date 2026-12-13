# PaperGlean agent guide

PaperGlean maintains a local per-user paper pool from daily feeds (the ones each reader lists in `profile.yaml`; arXiv and bioRxiv built in), conferences and journals (ingested on request). Interest and Explore Slots take turns picking and screening one paper at a time based on coverage of the pool, pre-read quality and Interest tiers. Each Card that passes Screening counts toward coverage for both paths. Open the local reading page and summarize Cards in chat. The user reads Cards and enters feedback at `/card`, and sees what recent Cards cover on the Map at `/map`.

## Playbooks

| User request | Playbook |
|---|---|
| "Set up PaperGlean" | [Setup](playbooks/setup.md), then [Create a profile](playbooks/create-profile.md) |
| "Build my research profile" | [Create a profile](playbooks/create-profile.md) |
| "Find seed papers for this topic" | [Seed research](playbooks/seed-research.md) |
| "Add ICLR 2026" / "Refresh JMLR" / "Support AISTATS" / "Add another daily feed" | [Add a venue](playbooks/add-venue.md) |
| "Fetch PDFs from another source" / "Change the full-text order" | [Add or reorder full-text sources](playbooks/add-fetcher.md) |
| "Add, remove, or refine this topic" | [Manage topics](playbooks/topics.md) |
| "Find emerging interests" / "What new interests am I showing?" | [Discover emerging interests](playbooks/discover.md) |
| "Show today's cards" / "Show unread cards" / "Give me another round today" / feedback in chat | [Cards](playbooks/cards.md) |
| "Deep-read the papers I marked" | [Deep reading](playbooks/deep-read.md) |
| "Archive this" in a deep-read conversation | [Archive a deep read](playbooks/deep-read.md#archive-a-deep-read) |
| "Set up Notion archiving" | [Archive a deep read](playbooks/deep-read.md#archive-a-deep-read) |
| "Calibrate quality" | [Quality review](playbooks/quality-review.md) |
| "Is PaperGlean healthy?" / "Why are so many papers rejected?" | Run `paperglean health` and walk through its `attention` items, using [Quality review](playbooks/quality-review.md), [Manage topics](playbooks/topics.md) and [Explain or tune settings](playbooks/settings.md) for the fixes |
| "What settings can I tune?" / "Adjust my quotas / quality bar" | [Explain or tune settings](playbooks/settings.md) |
| "Use a different embedding model" | [Explain or tune settings](playbooks/settings.md), [Embedding providers](docs/embedding-providers.md) |
| "Use another LLM provider" | [Explain or tune settings](playbooks/settings.md), [LLM backends](docs/llm-backends.md) |
| "Score biology papers" / "Add scoring guidance for my field" | [Screening rubrics](docs/rubrics.md) |
| "Write a plugin" / "Install this plugin" | [Writing plugins](docs/plugins.md) |
| "Review PR #12" / "Review my change before I open a PR" | [Reviewing pull requests](docs/development/reviewing.md) |

## Operating rules

- Show the proposed diff and get confirmation before writing `user/<user_id>/profile.yaml` or `user/<user_id>/settings.yaml` (including initial creation and any follow-up fix after a check).
- Never print, echo, or edit `user/shared/.env`. Name any variables that need attention and ask the user to update the file locally. Plugins may declare variables of their own; `paperglean check` names any that are unset.
- Never print, echo, or edit `user/<user_id>/notion.json`: the user writes their Notion token into it, and the archive skill's setup pins the database IDs there.
- On any PaperGlean command failure, run `paperglean check` first and diagnose from its output (or from `check`'s own diagnostics if it fails).
- `output_language` sets the language of prose people read: card summaries, assessments and reasons, deep reads, and your replies in chat. Everything PaperGlean stores as research vocabulary stays in English: topic `id`, `name` and `description`, `negative_constraints`, `quality_preferences`, cluster labels and keywords, and theme names and descriptions. When the user writes in Chinese, draft these fields in English and explain them in Chinese; do not add translated copies.
- Databases upgrade their schema automatically when opened. If a command says the database has a newer schema version than this PaperGlean supports, ask the user to update the checkout; never edit the database.
- A plugin is arbitrary Python that runs with the user's privileges. Before copying or installing one the user did not write, tell them so and get confirmation.
- The user must run `paperglean openreview-login` in their own terminal and enter the 2FA code there.
- Invoke CLI commands with `uv run paperglean ...` from the repo root, or `uv run --project /path/to/paperglean paperglean ...` elsewhere.
- Default data root is `user/`; use `PAPERGLEAN_HOME` when set. Templates stay in the repo's `user/` directory.
- If multiple users exist and the user hasn't identified themselves, ask for their user ID and pass `--user <user_id>` before the subcommand on every command for that user.
- `AGENTS.md` and `CLAUDE.md` are tracked project files. Never add them to `.gitignore`, even if global or user-level instructions say to.

## Paper tools

You can run PaperGlean's paper commands alongside your own search and fetch tools whenever they help; they use the shared API keys, OpenReview token, and rate limits.
In this repository, use these commands rather than a `papers` (paper-server) MCP server, even when one is registered: the commands share this checkout's cache, keys, and card references.

| Need | Command |
|---|---|
| Keyword search in one source | `paperglean paper search <source> "<keywords>"` (built-in: `s2`, `arxiv`, `openreview`, `openalex`, `pubmed`) |
| Full record or seed verification | `paperglean paper show <ref>` |
| Papers citing it / papers it cites | `paperglean paper citations <ref>` / `paperglean paper references <ref>` |
| Papers similar to examples | `paperglean paper similar <ref>... [--not <ref>...]` |
| Full text, outline and figure pages | `paperglean paper fetch <ref> --route ml\|ai4bio [--via <fetcher>...] [--sections <id>...]` |

- Sources: `s2` (Semantic Scholar) for broad search across fields and venues, and the only source for `citations`, `references`, and `similar`; `openalex` for broad search with DOIs and open-access links; `openreview` for conference papers, including those under review; `arxiv` for preprints; `pubmed` for biomedicine (`NCBI_API_KEY` is optional). bioRxiv full text needs the user's own `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in `user/shared/.env` (requester-pays; ask the user to add them). `search.sources` in settings chooses which are offered and which is the default; plugins add more. `paperglean check` prints the list.
- Some OpenReview requests need the cached token. If a command says to run `paperglean openreview-login`, ask the user to run it.
- Write queries as plain keywords; PaperGlean translates them for each source.
- `search`, `citations`, `references`, and `similar` share `--since YYYY`, `--sort relevance|date|citations`, and `--limit N` (default 10, max 100). Sorting reorders the top hits, not the whole source. Results include citation counts and full abstracts.
- Refs: `arxiv:<id>`, `doi:<doi>`, `openreview:<id>`, `openalex:<W id>`, `s2:<id>`, `pmid:<id>`, `pmcid:PMC<n>`, `title:"<exact title>"`, a paper URL (arXiv, DOI, OpenReview, OpenAlex, Semantic Scholar, PubMed, PMC or bioRxiv), or a card ref `YYYY-MM-DD/N`.
- `fetch` prints a temporary directory with `paper.md` (full text), `outline.json`, `figures/index.json`, and `figures/page-N.png` (rendered pages with figure captions), then the venue and review status and the outline: each section's id (`3`, `B.1`, `references`), kind, line range in `paper.md` and size. Read `paper.md` by section line range; `--sections 3 B.1` (or a range `2..5`, or `main`) prints chosen sections, reusing the copy in `--out DIR` when there is one. To read a figure, find its page in `figures/index.json` and view that PNG.
- `fetch` needs `--route`: `ml` for arXiv and OpenReview papers and ML conferences and journals; `ai4bio` for journal articles with a DOI, PubMed or PMC records, and bioRxiv. It tries that route's full-text fetchers (`fulltext.ml` or `fulltext.ai4bio` in settings), as `search` offers the sources in `search.sources`, and records the route, the text's source and whether it is the published version or a preprint (`text_version`), and each fetcher's failure, in `meta.json`; when a route finds nothing the error names the other one. `--via NAME` (repeatable) runs only those fetchers, which is how to test a new one. A deep-read message already names the Card's route.
- Add `--json` to any paper command for structured output.

## Paths

| Path | Contents |
|---|---|
| `user/shared/.env.example` | Shared credentials template |
| `user/shared/.env` | Shared credentials and provider overrides (user-edited) |
| `user/shared/openreview_token.json` | Shared OpenReview token cache |
| `user/shared/plugins/*.py` | User plugins (venues, feeds, full-text fetchers, search sources, embedding providers, LLM backends, rubrics), loaded by every command before settings (API: `paperglean/plugin.py`; guide: `docs/plugins.md`) |
| `paperglean.plugins` entry points | Plugins from installed packages, loaded after the plugin files |
| `paperglean/resources/plugins/*.py` | Example plugins to copy |
| `user/shared/embeddings.sqlite3` | Shared embedding cache |
| `user/shared/venues.sqlite3` | Shared conference and journal records, reused by readers running `paperglean ingest` |
| `user/shared/venue-locks/` | Per-venue locks for filling the shared venue cache |
| `user/shared/{arxiv_api,arxiv_web,s2,openalex,openreview,ncbi,journals,biorxiv_s3}.lock` | Shared request schedules and cooldowns for paper sources |
| `user/shared/biorxiv-index.json` | The bioRxiv bucket archives the `biorxiv` fetcher has opened, with their DOIs, so each is read once |
| `user/alice.example/profile.yaml` | Onboarding profile template |
| `user/alice.example/settings.yaml` | Example per-user settings override |
| `user/<user_id>/profile.yaml` | Topics (with each one's Interest counts), seeds, schedule, feeds and arXiv categories, Explore quotas (by venue or set of venues), and quality preferences by contribution profile |
| `user/<user_id>/settings.yaml` | Optional per-user overrides (web port, venue decision mappings, etc.) |
| `user/<user_id>/seed-proposals/` | Seed research reports (one per topic) |
| `user/<user_id>/archive/` | Markdown notes from deep-reading conversations |
| `user/<user_id>/notion.json` | The user's Notion token and pinned databases; present only when deep reads are also filed in their own Notion workspace (user-written, mode 600) |
| `user/<user_id>/data/` | Database, Membership Model reports, and logs |
| `user/<user_id>/data/paperglean.sqlite3.v<N>.bak` | Automatic backup taken before a schema upgrade that rewrites tables |
| `user/<user_id>/data/gate/<topic_id>.yaml` | The topic's Membership Model report: seeds, background, Members, seed recovery, screening agreement |
| `user/<user_id>/data/interest.json` | The reader's Interest model and its report (`paperglean status` shows the report), replaced by each training |
| `user/<user_id>/data/topic-themes.json` | Topic themes `paperglean discover` drafted, with their cache key and the embedding calibration the card page reuses |
| `paperglean/resources/settings.yaml` | Bundled defaults for every user-tunable setting (developer-fixed values live in code) |
| `.claude/skills/` (linked from `.agents/skills/`) | Project skills `paperglean-explainer` and `paperglean-archiver`, the defaults for `deep_read` in settings |
| `docs/` | Guides for plugins, embedding providers, LLM backends and rubrics; `docs/development/` for contributors (database and queries, daily pipeline, settings sections, pull-request review) |
| `paperglean/testing.py` | Helpers for testing plugins offline |

## CLI

Pass `--user <user_id>` before the command to select a user (overrides `PAPERGLEAN_USER`). Report commands print JSON.

### Daily use

| Command | Runner | Purpose |
|---|---|---|
| `paperglean check` | Agent | Verify selected user, plugins (origin, what each registered, unset declared variables), settings (warning about keys it ignores), database schema version, credentials, the LLM backend and rubric, the embedding provider and papers waiting to be re-embedded, feeds and the topics' counts that use them, profile, seeds, OpenReview login (a warning only), and whether the daily schedule is registered |
| `paperglean daily [--force \| --extra [--quota interest.<published\|feed id>=N [--topic ID] \| --quota explore.<venue>[+<venue>...]=N]]` | Scheduler / agent | Collect the feeds the profile lists, train the Membership Models, screen each topic's unread Members one at a time by coverage for Interest cards (each daily feed's count on its own, and the published count from all the topic's listed venues together), screen Explore candidates, emit cards (`--force` reruns today's daily run and fills only slots still short of their quota; `--extra` appends another round today without affecting the daily schedule; `--quota` limits that round to one queue: Interest's published papers or one feed, or one Explore venue or set; `--topic` to one topic for Interest) |
| `paperglean web [--date D \| --unread]` | Agent / user | Open local card/feedback page |
| `paperglean cards [--date D \| --unread]` | Agent | List cards for today, date `D`, or unread across dates |
| `paperglean deep-read list [--date D]` | Agent | List pending deep reads, or all marks made on date `D` (profile timezone) |
| `paperglean deep-read done <ref>` | Agent | Mark that a deep-reading conversation started |
| `paperglean deep-read score <ref> <1-5> [--by agent\|reader] [--reason TEXT]` | Agent | Record the quality score a deep read ended with (the reader's own with `--by reader`); it calibrates Quality |
| `paperglean ingest <id> [--year Y \| --since D] [--limit N] [--dry-run] [--refresh]` | Agent | Add to the pool one conference edition (built-in: iclr, icml, neurips, colt; `--year`, default newest; the latest five are supported), new journal articles (built-in: jmlr, natmi, and through PubMed natmeth, natbiotech, natgenet, genomebiol, cellsyst, natcomm; `--since`, default where the last ingest stopped), or a feed's recent papers outside the daily run (`--since`, default the recency window). `--dry-run` previews records without touching the pool. `--refresh` fetches conference or journal records again |
| `paperglean paper search\|show\|citations\|references\|similar\|fetch` | Agent | Search, look up, and fetch papers (see [Paper tools](#paper-tools)) |
| `paperglean status` | Agent | Show recent runs, pool counts, ingested venues with paper counts and last ingest times (`ingested_sources`), each topic's Members, unread Members, covering cards and what the latest run screened and published (`topics`, with empty slots and why), for each topic whether its Slots draw Interest tiers, with its own AUC and why not (`interest_tiers.topics`), and processing diagnostics |
| `paperglean health` | Agent | One report: `attention` (actionable problems, each with what to do: high rejection rates and their main reason, Membership Model flags, a topic, or Explore, that does not rank by Interest and why, no low Quality ratings for a `tau_q` suggestion, rejection hotspots); `topics` (each topic's Membership Model: seeds, background, Member count, seed recovery, screening agreement, `attention` flags; the research map; Explore hit rates by selection method, cluster kind and interest tier); `quality` (quality agreement, the calibration, threshold suggestion, disagreements); `selection` over `select.window_days` (per path and venue: screened, passed, rejections by reason, tries per card; per drawn tier; distinct clusters per card; novelty fallbacks; agreement of pre-read quality with Quality by venue); `rejections` (research-map clusters with two or more rejections, by reason, with titles) |
| `paperglean gate-status` | Agent | Retiring: prints `health`'s `topics` section, with a notice on stderr |
| `paperglean discover [--no-llm]` | Agent | Propose topics from cards you engaged with outside your topics (one cached LLM call; `--no-llm` skips it), with a preview of what each would bring; spread topics; topics whose Membership Model needs attention |
| `paperglean quality-review` | Agent | Retiring: prints `health`'s `quality` section, with a notice on stderr |

### Setup and maintenance

| Command | Runner | Purpose |
|---|---|---|
| `paperglean user add <user_id>` | Agent / user | Create user directory and assign web port |
| `paperglean user list` | Agent / user | List users, web ports, and profile presence |
| `paperglean schedule install\|remove` | Agent | Install or remove the user's daily schedule; `check` reports whether it is registered |
| `paperglean mcp export <dir>` | Agent / user | Export the paper tools as paper-server, a standalone MCP project with its own deployment guide; its search sources and full-text routes are set with `PAPER_SEARCH_SOURCES`, `PAPER_FETCH_ORDER_ML` and `PAPER_FETCH_ORDER_AI4BIO` |
| `paperglean openreview-login` | User | Sign in interactively with 2FA and cache shared OpenReview token |
