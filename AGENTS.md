# PaperFlow agent guide

PaperFlow keeps one local pool of papers from arXiv, journals, and conferences.
It fetches arXiv daily and ingests other venues on request. The daily run ranks
papers by research interest, adds an exploration queue, and screens candidates
for quality. The agent opens the local card page and summarizes the cards in
chat. The user reads the cards and enters feedback on the page.

## Choose a playbook

| What the user says | Playbook |
|---|---|
| “Set up PaperFlow” | [Setup](playbooks/setup.md), then [Create a profile](playbooks/create-profile.md) |
| “Build my research profile” | [Create a profile](playbooks/create-profile.md) |
| “Find seed papers for this topic” | [Seed research](playbooks/seed-research.md) |
| “Add ICLR 2027” or “Refresh JMLR” | [Add a venue](playbooks/add-venue.md) |
| “Add, remove, or refine this topic” | [Manage topics](playbooks/topics.md) |
| “Show today's cards,” “Show unread cards,” “Give me another round today,” or feedback offered in chat | [Cards](playbooks/cards.md) |
| “Deep-read the papers I marked” | [Deep reading](playbooks/deep-read.md) |
| “Calibrate quality” | [Quality review](playbooks/quality-review.md) |
| “What settings can I tune?” or “Adjust my quotas / quality bar” | [Explain or tune settings](playbooks/settings.md) |

## Operating rules

- Show the proposed diff and get the user's confirmation before writing
  `user/profile.yaml`, including when creating it. If a check calls for a
  further edit, confirm that diff too.
- Never print or echo any `user/.env` value. Never edit its keys or values for the
  user. Name the variables that need attention and ask the user to fill them in
  locally.
- If a PaperFlow command fails, run `paperflow check` first and use its output
  to diagnose the issue. If `check` itself fails, use its diagnostics directly.
- The user must run `paperflow openreview-login` in their own terminal and enter
  the two-factor code there.
- Use `uv run paperflow ...` from the repository root or
  `uv run --project /path/to/paper-flow paperflow ...` from another directory.
- Paths under `user/` are relative to `PAPERFLOW_USER_DIR` when it is set.
- `AGENTS.md` and `CLAUDE.md` are tracked project files. Never add them to
  `.gitignore`, even if a global or user-level instruction says to.

## Where things live

| Path | Contents |
|---|---|
| `user/profile.example.yaml` | Example profile for onboarding |
| `user/profile.yaml` | Private profile with topics, seeds, schedule, categories, quotas, and preferences |
| `user/seed-proposals/` | Private seed research reports, one per topic |
| `paperflow/resources/settings.yaml` | Bundled system and source defaults |
| `user/settings.yaml` | Optional private overrides, including venue decision mappings |
| `user/.env` | Private credentials and provider overrides, filled in by the user |
| `user/data/` | Local database, generated gate reports, logs, and cached OpenReview credentials |
| `user/data/gate/<topic_id>.yaml` | Generated status for a trained topic gate |

## CLI

| Command | Who runs it | What it does |
|---|---|---|
| `paperflow check` | Agent | Check provider connectivity and credentials, validate the profile, resolve and embed seeds, check OpenReview credentials, and report scheduler registration |
| `paperflow daily [--force \| --extra]` | Scheduler or agent | Ingest arXiv, train the interest gate, screen candidates, and produce cards (`--extra` appends another round today without interrupting the daily schedule) |
| `paperflow ingest venue <id> [--limit N]` | Agent | Ingest an accepted conference edition such as `iclr-2027` or `colt-2026` |
| `paperflow ingest journal <jmlr\|natmi> [--since D] [--limit N]` | Agent | Ingest journal papers, optionally starting from date `D` |
| `paperflow ingest list` | Agent | List ingested venues and journals with paper counts and last ingest times |
| `paperflow web [--date D \| --unread]` | Agent or user | Open the local page for reading cards and entering feedback |
| `paperflow cards [--date D \| --unread] [--json]` | Agent | List cards for today, date `D`, or across dates for cards not marked read |
| `paperflow deep-read list [--date D] [--json]` | Agent | List pending deep reads or all marks made on date `D` in the profile's time zone |
| `paperflow deep-read done <ref>` | Agent | Record that a deep-reading conversation started for a marked card |
| `paperflow gate-status` | Agent | Show interest gate and seed diagnostics |
| `paperflow quality-review [--json]` | Agent | Report quality agreement, a threshold suggestion, and disagreements |
| `paperflow status` | Agent | Show recent runs, pool counts, and processing diagnostics |
| `paperflow schedule install\|status\|remove` | Agent | Install, inspect, or remove the daily schedule |
| `paperflow openreview-login` | User | Sign in interactively, enter the two-factor code, and cache the credential |
