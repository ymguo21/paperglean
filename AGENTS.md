# PaperGlean agent guide

PaperGlean maintains a local per-user paper pool from arXiv (fetched daily), conferences, and journals (ingested on request). The daily run ranks papers by research interest, adds an exploration queue, and screens candidates for quality. You open the local card page and summarize cards in chat; the user reads cards and enters feedback on the page.

## Playbooks

| User request | Playbook |
|---|---|
| "Set up PaperGlean" | [Setup](playbooks/setup.md), then [Create a profile](playbooks/create-profile.md) |
| "Build my research profile" | [Create a profile](playbooks/create-profile.md) |
| "Find seed papers for this topic" | [Seed research](playbooks/seed-research.md) |
| "Add ICLR 2026" / "Refresh JMLR" / "Support AISTATS" | [Add a venue](playbooks/add-venue.md) |
| "Fetch PDFs from another source" / "Change the full-text order" | [Add or reorder full-text sources](playbooks/add-fetcher.md) |
| "Add, remove, or refine this topic" | [Manage topics](playbooks/topics.md) |
| "Find emerging interests" / "What new interests am I showing?" | [Discover emerging interests](playbooks/discover.md) |
| "Show today's cards" / "Show unread cards" / "Give me another round today" / feedback in chat | [Cards](playbooks/cards.md) |
| "Deep-read the papers I marked" | [Deep reading](playbooks/deep-read.md) |
| "Archive this" in a deep-read conversation | [Archive a deep read](playbooks/deep-read.md#archive-a-deep-read) |
| "Calibrate quality" | [Quality review](playbooks/quality-review.md) |
| "What settings can I tune?" / "Adjust my quotas / quality bar" | [Explain or tune settings](playbooks/settings.md) |

## Operating rules

- Show the proposed diff and get confirmation before writing `user/<user_id>/profile.yaml` or `user/<user_id>/settings.yaml` (including initial creation and any follow-up fix after a check).
- Never print, echo, or edit `user/shared/.env`. Name any variables that need attention and ask the user to update the file locally.
- On any PaperGlean command failure, run `paperglean check` first and diagnose from its output (or from `check`'s own diagnostics if it fails).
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
| Keyword search in one source | `paperglean paper search <arxiv\|openreview\|s2\|pubmed> "<keywords>"` |
| Full record or seed verification | `paperglean paper show <ref>` |
| Papers citing it / papers it cites | `paperglean paper citations <ref>` / `paperglean paper references <ref>` |
| Papers similar to examples | `paperglean paper similar <ref>... [--not <ref>...]` |
| Full text and figure pages | `paperglean paper fetch <ref> [--via <fetcher>...]` |

- Sources: `s2` (Semantic Scholar) for broad search across fields and venues, and the only source for `citations`, `references`, and `similar`; `openreview` for conference papers, including those under review; `pubmed` for biomedical journals; `arxiv` for preprints.
- Some OpenReview requests need the cached token. If a command says to run `paperglean openreview-login`, ask the user to run it.
- Write queries as plain keywords; PaperGlean translates them for each source.
- `search`, `citations`, `references`, and `similar` share `--since YYYY`, `--sort relevance|date|citations`, and `--limit N` (default 10, max 100). Sorting reorders the top hits, not the whole source. Results include citation counts and full abstracts.
- Refs: `arxiv:<id>`, `doi:<doi>`, `openreview:<id>`, `pmid:<n>`, `s2:<id>`, `title:"<exact title>"`, a paper URL, or a card ref `YYYY-MM-DD/N`.
- `fetch` prints a temporary directory with `paper.md` (full text), `figures/index.json`, and `figures/page-N.png` (rendered pages with figure captions). To read a figure, find its page in `figures/index.json` and view that PNG.
- `fetch` tries the full-text fetchers in `fulltext.order` (settings) and records each one's failure in `meta.json`; `--via NAME` (repeatable) runs only those, which is how to test a new fetcher.
- Add `--json` to any paper command for structured output.

## Paths

| Path | Contents |
|---|---|
| `user/shared/.env.example` | Shared credentials template |
| `user/shared/.env` | Shared credentials and provider overrides (user-edited) |
| `user/shared/openreview_token.json` | Shared OpenReview token cache |
| `user/shared/plugins/*.py` | User venue and full-text fetcher plugins, loaded by every command (API: `paperglean/plugin.py`) |
| `user/shared/embeddings.sqlite3` | Shared embedding cache |
| `user/shared/{arxiv_api,arxiv_web,s2,ncbi,openreview,journals}.lock` | Shared request schedules and cooldowns for paper sources |
| `user/alice.example/profile.yaml` | Onboarding profile template |
| `user/alice.example/settings.yaml` | Example per-user settings override |
| `user/<user_id>/profile.yaml` | Topics, seeds, schedule, categories, quotas, and preferences |
| `user/<user_id>/settings.yaml` | Optional per-user overrides (web port, venue decision mappings, etc.) |
| `user/<user_id>/seed-proposals/` | Seed research reports (one per topic) |
| `user/<user_id>/archive/` | Markdown notes from deep-reading conversations |
| `user/<user_id>/data/` | Database, gate reports, and logs |
| `user/<user_id>/data/gate/<topic_id>.yaml` | Trained topic gate status |
| `paperglean/resources/settings.yaml` | Bundled defaults for every user-tunable setting (developer-fixed values live in code) |
| `.claude/skills/` (linked from `.agents/skills/`) | Project skills `paperglean-deep-read` and `paperglean-archive` |

## CLI

| Command | Runner | Purpose |
|---|---|---|
| `paperglean --user <user_id> <command>` | Agent / user | Select user (overrides `PAPERGLEAN_USER`) |
| `paperglean user add <user_id>` | Agent / user | Create user directory and assign web port |
| `paperglean user list` | Agent / user | List users, web ports, and profile presence |
| `paperglean check` | Agent | Verify selected user, credentials, providers, profile, seeds, OpenReview login (a warning only), and scheduler |
| `paperglean daily [--force \| --extra]` | Scheduler / agent | Ingest arXiv, train gate, screen candidates, emit cards (`--extra` appends another round today without affecting the daily schedule) |
| `paperglean ingest venue <id> [--year Y] [--limit N] [--dry-run]` | Agent | Ingest accepted papers from one edition of a conference (built-in: iclr, icml, neurips, colt; default newest; the latest five are supported). `--dry-run` previews records without touching the pool |
| `paperglean ingest journal <id> [--since D] [--limit N] [--dry-run]` | Agent | Ingest journal papers (built-in: jmlr, natmi), optionally from date `D` |
| `paperglean ingest list` | Agent | List ingested venues/journals, paper counts, and last ingest times |
| `paperglean web [--date D \| --unread]` | Agent / user | Open local card/feedback page |
| `paperglean cards [--date D \| --unread] [--json]` | Agent | List cards for today, date `D`, or unread across dates |
| `paperglean deep-read list [--date D] [--json]` | Agent | List pending deep reads, or all marks made on date `D` (profile timezone) |
| `paperglean deep-read done <ref>` | Agent | Mark that a deep-reading conversation started |
| `paperglean deep-read archive <ref>` | Agent | Read a Markdown note from stdin, add the card metadata, save SVG figures beside it, and print the archive path |
| `paperglean paper search\|show\|citations\|references\|similar\|fetch` | Agent | Search, look up, and fetch papers (see [Paper tools](#paper-tools)) |
| `paperglean gate-status` | Agent | Show interest gate and seed diagnostics, the research map, and Explore hit rates by selection method |
| `paperglean quality-review [--json]` | Agent | Show quality agreement, threshold suggestion, and disagreements |
| `paperglean discover [--json]` | Agent | List emerging interests from the research map, spread topics, and liked cards outside your topics |
| `paperglean status` | Agent | Show recent runs, pool counts, and processing diagnostics |
| `paperglean schedule install\|status\|remove` | Agent | Install, inspect, or remove the user's daily schedule |
| `paperglean mcp export <dir>` | Agent / user | Export the paper tools as paper-server, a standalone MCP project with its own deployment guide |
| `paperglean openreview-login` | User | Sign in interactively with 2FA and cache shared OpenReview token |
