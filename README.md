# PaperFlow

PaperFlow is a local-first, personal research feed operated by your coding agent.
Every day it pulls new papers from arXiv, conferences, and journals, ranks them
against your research interests, screens the best candidates using full-text
sections, and presents concise reading cards in a calm local web UI. Your
ratings feed straight back into the next day's ranking and quality calibration.

## How it works

![How PaperFlow works](docs/how-it-works.jpg)

1. **One local paper pool.** arXiv categories are fetched automatically every
   day. Accepted conference papers (ICLR, NeurIPS, ICML, COLT) and journal
   articles (JMLR, Nature Machine Intelligence) are ingested into the same pool
   whenever you ask. Everything—metadata, embeddings, screenings, and
   feedback—lives in one local SQLite database under `user/`.
2. **Interest ranking + Exploration.** Each active topic trains a lightweight
   embedding classifier from your seed papers and grows smarter with every
   interest rating you give. A separate **Explore** queue surfaces promising
   work outside your defined topics so your feed never turns into an echo
   chamber.
3. **Full-text section extraction & quality screening.** Rather than judging
   from abstracts alone, PaperFlow extracts the outline, introduction, and
   conclusion from arXiv HTML or the paper's PDF. An LLM writes a plain-language
   **gist** plus a structured **Problem / Idea / Contribution** breakdown, then
   assigns a calibrated **1–5 quality score** with a written rationale (guided
   by contribution type, your research preferences, and a hard cap at 2 for
   major soundness concerns).
4. **Local reading page & closed feedback loop.** Browse daily cards in a local
   web page with Light, Warm (low-blue-light), and Dark themes. Mark papers as
   **Read** to track daily progress and long-term milestones, score **Interest**
   and **Quality** (1–5), or leave notes. Interest ratings retrain the next
   day's topic gates; quality ratings measure alignment with the screener and
   guide future calibration.

## Quick start

You need Python 3.12, [uv](https://docs.astral.sh/uv/), an LLM provider that
supports the OpenAI Responses API, and a Gemini API key for embeddings.

```sh
git clone REPOSITORY_URL paper-flow && cd paper-flow
uv sync
cp user/.env.example user/.env
```

Fill in `user/.env` (model and endpoint defaults are already pre-filled):

| Variable | Value |
|---|---|
| `LLM_API_KEY` | Key for your LLM provider. Change `LLM_MODEL` and `LLM_BASE_URL` if you don't use OpenAI. |
| `EMBED_API_KEY` | Gemini key from [Google AI Studio](https://aistudio.google.com/apikey) |
| `OPENREVIEW_USERNAME`, `OPENREVIEW_PASSWORD` | Optional. Your [OpenReview](https://openreview.net) account, needed to ingest OpenReview conferences |
| `S2_API_KEY` | Optional. A [Semantic Scholar](https://www.semanticscholar.org/product/api) key for seed research and title-resolution fallback |

Then open your coding agent in the repository and say **"Set up PaperFlow."**
The agent verifies your setup, researches seed papers and builds your research
profile with you, runs the first batch, and installs the daily schedule.

## Working with your agent

PaperFlow is designed to be operated through natural conversation with your
coding agent. It follows the [playbooks](playbooks/) and always shows a diff
for your confirmation before editing `user/profile.yaml`.

| What you want to do | What to say to your agent | What happens |
|---|---|---|
| **Read today's cards** | *"Show me today's cards."* | Opens the local card page and summarizes today's batch by topic and queue in chat. |
| **Get another round today** | *"Give me another round of papers today."* / *"Add two more rounds today."* | Runs `paperflow daily --extra` to screen fresh papers from the pool and append new cards to today's feed without disrupting the daily schedule. |
| **Add venues to the pool** | *"Add ICLR 2027 to my pool."* / *"Refresh JMLR."* / *"Add NeurIPS 2025."* | Ingests accepted conference papers or journal articles, normalizes decision tiers, and embeds them into your local pool. |
| **Manage research topics** | *"Add a topic on model merging."* / *"Refine my in-context learning topic."* / *"Retire this topic."* | Automatically researches and verifies seed papers, updates `user/profile.yaml` after your confirmation, and updates topic gates. |
| **Calibrate quality screening** | *"Calibrate the quality scores."* | Compares LLM quality scores with yours, highlights disagreements, and suggests `tau_q` threshold or preference updates. |
| **Understand or tune settings** | *"What settings can I tune?"* / *"Show more arXiv papers and raise the quality bar."* | Explains your quotas, quality bar, and ranking knobs in plain language, and applies confirmed edits for you. |

### Using the reading page directly

- Open the page anytime with `uv run paperflow web` (or `uv run paperflow web --date YYYY-MM-DD`).
- On a remote machine, forward port `8573` with `ssh -L 8573:127.0.0.1:8573 user@host` and open the printed URL locally.

## Data & configuration

All private files—your profile (`user/profile.yaml`), credentials (`user/.env`),
seed proposals (`user/seed-proposals/`), and local SQLite database
(`user/data/`)—live under `user/`, which git ignores. Set `PAPERFLOW_USER_DIR`
to store them elsewhere. See [AGENTS.md](AGENTS.md) for the full CLI reference
and playbook map.

## License

PaperFlow is available under the [MIT License](LICENSE).
