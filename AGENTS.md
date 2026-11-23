# PaperFlow agent guide

PaperFlow maintains a local per-user paper pool from arXiv (fetched daily), conferences, and journals (ingested on request). The daily run ranks papers by research interest, adds an exploration queue, and screens candidates for quality. You open the local card page and summarize cards in chat; the user reads cards and enters feedback on the page.

## Playbooks

| User request | Playbook |
|---|---|
| "Set up PaperFlow" | [Setup](playbooks/setup.md), then [Create a profile](playbooks/create-profile.md) |
| "Build my research profile" | [Create a profile](playbooks/create-profile.md) |
| "Find seed papers for this topic" | [Seed research](playbooks/seed-research.md) |
| "Add ICLR 2026" / "Refresh JMLR" | [Add a venue](playbooks/add-venue.md) |
| "Add, remove, or refine this topic" | [Manage topics](playbooks/topics.md) |
| "Show today's cards" / "Show unread cards" / "Give me another round today" / feedback in chat | [Cards](playbooks/cards.md) |
| "Deep-read the papers I marked" | [Deep reading](playbooks/deep-read.md) |
| "Archive this" in a deep-read conversation | [Archive a deep read](playbooks/deep-read.md#archive-a-deep-read) |
| "Calibrate quality" | [Quality review](playbooks/quality-review.md) |
| "What settings can I tune?" / "Adjust my quotas / quality bar" | [Explain or tune settings](playbooks/settings.md) |

## Operating rules

- Show the proposed diff and get confirmation before writing `user/<user_id>/profile.yaml` or `user/<user_id>/settings.yaml` (including initial creation and any follow-up fix after a check).
- Never print, echo, or edit `user/shared/.env`. Name any variables that need attention and ask the user to update the file locally.
- On any PaperFlow command failure, run `paperflow check` first and diagnose from its output (or from `check`'s own diagnostics if it fails).
- The user must run `paperflow openreview-login` in their own terminal and enter the 2FA code there.
- Invoke CLI commands with `uv run paperflow ...` from the repo root, or `uv run --project /path/to/paper-flow paperflow ...` elsewhere.
- Default data root is `user/`; use `PAPERFLOW_HOME` when set. Templates stay in the repo's `user/` directory.
- If multiple users exist and the user hasn't identified themselves, ask for their user ID and pass `--user <user_id>` before the subcommand on every command for that user.
- `AGENTS.md` and `CLAUDE.md` are tracked project files. Never add them to `.gitignore`, even if global or user-level instructions say to.

## Paper tools

You can run PaperFlow's paper commands alongside your own search and fetch tools whenever they help; they use the shared API keys, OpenReview token, and rate limits.

| Need | Command |
|---|---|
| Keyword search in one source | `paperflow paper search <arxiv\|openreview\|s2\|pubmed> "<keywords>"` |
| Full record or seed verification | `paperflow paper show <ref>` |
| Papers citing it / papers it cites | `paperflow paper citations <ref>` / `paperflow paper references <ref>` |
| Papers similar to examples | `paperflow paper similar <ref>... [--not <ref>...]` |
| Full text and figure pages | `paperflow paper fetch <ref>` |

- Sources: `s2` (Semantic Scholar) for broad search across fields and venues, and the only source for `citations`, `references`, and `similar`; `openreview` for conference papers, including those under review; `pubmed` for biomedical journals; `arxiv` for preprints.
- Some OpenReview requests need the cached token. If a command says to run `paperflow openreview-login`, ask the user to run it.
- Write queries as plain keywords; PaperFlow translates them for each source.
- `search`, `citations`, `references`, and `similar` share `--since YYYY`, `--sort relevance|date|citations`, and `--limit N` (default 10, max 100). Sorting reorders the top hits, not the whole source. Results include citation counts and full abstracts.
- Refs: `arxiv:<id>`, `doi:<doi>`, `openreview:<id>`, `pmid:<n>`, `s2:<id>`, `title:"<exact title>"`, a paper URL, or a card ref `YYYY-MM-DD/N`.
- `fetch` prints a temporary directory with `paper.md` (full text), `figures/index.json`, and `figures/page-N.png` (rendered pages with figure captions). To read a figure, find its page in `figures/index.json` and view that PNG.
- Add `--json` to any paper command for structured output.

## Paths

| Path | Contents |
|---|---|
| `user/shared/.env.example` | Shared credentials template |
| `user/shared/.env` | Shared credentials and provider overrides (user-edited) |
| `user/shared/openreview_token.json` | Shared OpenReview token cache |
| `user/shared/embeddings.sqlite3` | Shared embedding cache |
| `user/shared/{arxiv,s2,ncbi}.lock` | Shared rate-limit locks and timestamps for arXiv, Semantic Scholar, and NCBI |
| `user/alice.example/profile.yaml` | Onboarding profile template |
| `user/alice.example/settings.yaml` | Example per-user settings override |
| `user/<user_id>/profile.yaml` | Topics, seeds, schedule, categories, quotas, and preferences |
| `user/<user_id>/settings.yaml` | Optional per-user overrides (web port, venue decision mappings, etc.) |
| `user/<user_id>/seed-proposals/` | Seed research reports (one per topic) |
| `user/<user_id>/archive/` | Markdown notes from deep-reading conversations |
| `user/<user_id>/data/` | Database, gate reports, and logs |
| `user/<user_id>/data/gate/<topic_id>.yaml` | Trained topic gate status |
| `paperflow/resources/settings.yaml` | Bundled system and source defaults |
| `.claude/skills/` (linked from `.agents/skills/`) | Project skills `paperflow-deep-read` and `paperflow-archive` |

## CLI

| Command | Runner | Purpose |
|---|---|---|
| `paperflow --user <user_id> <command>` | Agent / user | Select user (overrides `PAPERFLOW_USER`) |
| `paperflow user add <user_id>` | Agent / user | Create user directory and assign web port |
| `paperflow user list` | Agent / user | List users, web ports, and profile presence |
| `paperflow check` | Agent | Verify selected user, credentials, providers, profile, seeds, OpenReview login (a warning only), and scheduler |
| `paperflow daily [--force \| --extra]` | Scheduler / agent | Ingest arXiv, train gate, screen candidates, emit cards (`--extra` appends another round today without affecting the daily schedule) |
| `paperflow ingest venue <iclr\|icml\|neurips\|colt> [--year Y] [--limit N]` | Agent | Ingest accepted papers from one edition (default newest; the latest five are supported) |
| `paperflow ingest journal <jmlr\|natmi> [--since D] [--limit N]` | Agent | Ingest journal papers, optionally from date `D` |
| `paperflow ingest list` | Agent | List ingested venues/journals, paper counts, and last ingest times |
| `paperflow web [--date D \| --unread]` | Agent / user | Open local card/feedback page |
| `paperflow cards [--date D \| --unread] [--json]` | Agent | List cards for today, date `D`, or unread across dates |
| `paperflow deep-read list [--date D] [--json]` | Agent | List pending deep reads, or all marks made on date `D` (profile timezone) |
| `paperflow deep-read done <ref>` | Agent | Mark that a deep-reading conversation started |
| `paperflow deep-read archive <ref>` | Agent | Read a Markdown note from stdin, add the card metadata, save SVG figures beside it, and print the archive path |
| `paperflow paper search\|show\|citations\|references\|similar\|fetch` | Agent | Search, look up, and fetch papers (see [Paper tools](#paper-tools)) |
| `paperflow gate-status` | Agent | Show interest gate and seed diagnostics |
| `paperflow quality-review [--json]` | Agent | Show quality agreement, threshold suggestion, and disagreements |
| `paperflow status` | Agent | Show recent runs, pool counts, and processing diagnostics |
| `paperflow schedule install\|status\|remove` | Agent | Install, inspect, or remove the user's daily schedule |
| `paperflow openreview-login` | User | Sign in interactively with 2FA and cache shared OpenReview token |
