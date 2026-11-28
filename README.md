# PaperGlean

[![CI](https://github.com/ymguo21/paperglean/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ymguo21/paperglean/actions/workflows/ci.yml)

**Turn the daily paper flood into calibrated reading cards and agent-guided deep reads.**

PaperGlean is a 100% local, personal research feed operated by your coding agent.
Every day it pulls fresh preprints from arXiv alongside accepted papers from top
conferences and journals, curates candidates around your taste, screens them
using key sections, and presents concise reading cards on a local web page. Your
ratings train tomorrow's feed and sharpen your quality bar—and marking any card
for **Deep read** hands it straight to your coding agent for a dedicated
full-paper Q&A conversation.

## How it works

![How PaperGlean works](docs/how-it-works.jpg)

1. **Collect into one local library.** Fresh arXiv preprints are pulled
   automatically every day (plugins can add other daily feeds). Accepted conference papers (ICLR, NeurIPS, ICML,
   COLT) and journal articles (JMLR, Nature Machine Intelligence) join the same
   local SQLite pool under `user/<user_id>/data/` whenever you ask.
2. **Curate for taste and discovery.** Each active **Interest** topic learns
   your taste from your seed papers and, over time, your past ratings. A
   companion **Explore** path sparks discovery beyond your usual topics: it
   groups the pool into a weekly **research map** of clusters and draws one
   paper per cluster, favoring clusters near your topics and those whose cards
   you rated highly. You can set per-venue quotas for each Interest topic and
   for Explore, or turn off either path in your profile.
3. **Screen with lightweight section parsing.** The **Section Extractor** finds
   the full text the same way deep reading does (by default arXiv HTML, then a
   PDF from arXiv, the venue, OpenReview, OpenAlex, or Semantic Scholar; the
   order is configurable and plugins can add sources) and keeps
   only the outline, introduction, and conclusion—reading past the abstract
   without full-document overhead. The **LLM
   Screener** then distills a plain-language **gist** and **Problem / Idea /
   Contribution** breakdown, giving a **1–5 quality score** with a rationale
   guided by the contribution type and your preferences (major soundness
   concerns cap the score at 2).
4. **Read, calibrate, and deep-dive with your agent.** Browse your cards on a
   local page with Light, Sage, Warm, and Dark themes. Mark cards **Read** to
   track progress, rate **Interest** and **Quality** (1–5), or leave notes—your
   interest ratings train tomorrow's feed, while your quality ratings sharpen
   your quality bar. Click a card's **Interest** score to see why it was
   recommended: its topic rank, the closest seeds and rated cards, its Explore
   cluster, and whether screening agreed with the topic. Click **Deep read** on any card to start a dedicated
   full-paper Q&A chat with your coding agent (one chat per paper).

## Quick start

You need Python 3.12 (3.13 and 3.14 also work), [uv](https://docs.astral.sh/uv/), an LLM provider that
supports the OpenAI Responses API, and a Gemini API key for embeddings. Other LLM
protocols and embedding providers, including local servers, are covered under
[Extending PaperGlean](#extending-paperglean).

```sh
git clone https://github.com/ymguo21/paperglean.git && cd paperglean
uv sync
cp user/shared/.env.example user/shared/.env
uv run paperglean user add alice
```

Replace `alice` with your user ID, or have the agent create the user during
setup. Fill in `user/shared/.env`. The template provides an example LLM model
ID, endpoint defaults, and an embedding model.

| Variable | Value |
|---|---|
| `LLM_API_KEY` | Key for your LLM provider |
| `LLM_MODEL` | Required. Model ID from your LLM provider |
| `LLM_BASE_URL` | Responses API base URL for your LLM provider. Defaults to the OpenAI API |
| `EMBED_API_KEY` | Gemini key from [Google AI Studio](https://aistudio.google.com/apikey). Not needed when `embedding.provider` is `openai` and `EMBED_BASE_URL` points at a local OpenAI-compatible server |
| `OPENREVIEW_USERNAME`, `OPENREVIEW_PASSWORD` | Optional. Your [OpenReview](https://openreview.net) account for conference ingest and PDF downloads during screening and deep reading |
| `S2_API_KEY` | Optional. Raises the [Semantic Scholar](https://www.semanticscholar.org/product/api) limit for `paperglean paper` and seed title resolution |
| `OPENALEX_API_KEY` | Optional. [OpenAlex](https://openalex.org) API key used for OpenAlex search and when looking up open-access PDFs |

Then open your coding agent in the repository and say **"Set up PaperGlean."**
The agent checks your setup, researches seed papers and builds your research
profile with you, runs the first batch, and installs the daily schedule.

After an interactive OpenReview login, PaperGlean refreshes the access token
automatically while OpenReview accepts the cached refresh token. `paperglean
check` reports the cached expiry times and tells you when to sign in again.

### Platform support

PaperGlean runs on Linux and macOS. On Windows, use
[WSL](https://learn.microsoft.com/windows/wsl/): PaperGlean relies on `fcntl` file locks, which
Windows lacks, and schedules the daily run with a systemd user timer on Linux or a launchd agent
on macOS. Under WSL, enable systemd before running `paperglean schedule install`.

## Working with your agent

You operate PaperGlean by talking to your coding agent. It follows the
[playbooks](playbooks/) and shows a diff for your confirmation before editing
`user/<user_id>/profile.yaml`.

| What you want to do | What to say to your agent | What happens |
|---|---|---|
| **Read today's cards** | *"Show me today's cards."* | Opens the card page and summarizes today's batch by topic and queue in chat. |
| **Deep-read marked papers** | *"Deep-read the papers I marked today."* | Starts a separate conversation for each marked paper so you can ask follow-up questions. |
| **Archive a deep read** | *"Archive this."* in the paper's deep-read conversation | Distills the explanation and discussion into a Markdown note with PaperGlean metadata for later Notion import. |
| **Get another round today** | *"Give me another round of papers today."* / *"Add two more rounds today."* | Runs `paperglean daily --extra` to screen fresh papers from the pool and append new cards to today's page. The daily schedule is unaffected. |
| **Add venues to the pool** | *"Add ICLR 2026 to my pool."* / *"Refresh JMLR."* | Ingests accepted conference papers (one of the latest editions) or journal articles, maps decisions to tiers, and embeds them. Other venues can be added as small plugins. |
| **Find emerging interests** | *"Find emerging interests."* | Lists research-map clusters outside your topics whose cards you keep rating highly, and helps turn one into a topic. |
| **Manage research topics** | *"Add a topic on model merging."* / *"Refine my in-context learning topic."* / *"Retire this topic."* | Researches and verifies seed papers, then updates your profile after your confirmation. |
| **Calibrate quality screening** | *"Calibrate the quality scores."* | Compares the LLM's quality scores with yours, lists disagreements, and suggests a `tau_q` threshold or preference changes. |
| **Understand or tune settings** | *"What settings can I tune?"* / *"Show more arXiv papers and raise the quality bar."* | Explains your quotas, quality bar, and ranking settings, and applies the edits you confirm. |

### Using the reading page directly

- Open the page with `uv run paperglean --user alice web`, adding `--date YYYY-MM-DD` for another day.
- On a remote machine, look up the user's port with `uv run paperglean user list`, forward it with `ssh -L PORT:127.0.0.1:PORT user@host`, and open the printed URL locally.
- Save a deep-read note with `uv run paperglean --user alice deep-read archive 2026-11-22/1 < note.md`, replacing the reference with your card's reference. The note is an explanation in the deep-read layout (three header lines, seven sections and a score line), optionally followed by `## Discussion notes` and `## Idea card`; the command checks the layout, adds frontmatter, saves inline SVG figures beside the note and prints the saved path. Add `--replace` to overwrite an earlier note.
- Choose other skills for deep reading and archiving, such as your own explainer or a Notion archiver, with `deep_read` in `user/<user_id>/settings.yaml`.

### Deploy the paper tools as an MCP server

PaperGlean's paper commands work locally as soon as it is installed. To give
other agents and cloud chats the same tools, export them as **paper-server**, a
standalone MCP project with its own deployment guide:

```sh
uv run paperglean mcp export ~/paper-server
```

Copy the directory to your server, open your coding agent in it and say
**"Deploy paper-server."** The agent follows the exported `AGENTS.md`: it
installs the environment, checks the tools against a known paper, connects the
server to an access path you choose (an authenticated reverse proxy, a private
network or an SSH tunnel), installs a systemd service and gives you the endpoint
to register. To update, export to the same directory again; `.env` and `state/`
are kept.

## Data and configuration

PaperGlean stores local files under `user/` by default. Set `PAPERGLEAN_HOME` to
use another directory. Git tracks the templates in `user/` and ignores
the local files.

- `user/<user_id>/` contains your `profile.yaml`, optional `settings.yaml`
  including the web port, seed proposals, `archive/` for deep-read notes, and
  `data/` for the database, gate reports, and logs.
- `user/shared/` holds provider credentials in `.env`, the OpenReview token
  cache, the embedding cache, shared pacing locks for paper sources, and
  `plugins/` for your own plugins.

Select a user with `--user <user_id>` or set `PAPERGLEAN_USER`. The option takes
precedence, and PaperGlean selects the only user automatically when neither is
set. Users sharing one OS account can access each other's directories and data.
See [AGENTS.md](AGENTS.md) for the CLI reference and playbook map.

## Extending PaperGlean

PaperGlean's sources and providers are registered extension points. A plugin is a Python file in
`user/shared/plugins/`, or an installed package that advertises the `paperglean.plugins`
entry-point group; [docs/plugins.md](docs/plugins.md) is the author's guide.

| To add | Write | Guide |
|---|---|---|
| A conference or journal | A venue plugin, often two lines for OpenReview, PMLR or Crossref venues | [Plugins](docs/plugins.md) |
| A source collected every day, like arXiv | A feed plugin | [Plugins](docs/plugins.md#feeds) |
| Another place to find a paper's PDF or text | A full-text fetcher | [Plugins](docs/plugins.md) |
| Another index for `paperglean paper search` | A search source; PubMed ships as the optional plugin `pubmed_search.py` | [Plugins](docs/plugins.md#search-sources) |
| Another embedding service or a local model | An embedding provider, or the built-in `openai` provider with `EMBED_BASE_URL` | [Embedding providers](docs/embedding-providers.md) |
| An LLM provider that does not speak the Responses API | An LLM backend | [LLM backends](docs/llm-backends.md) |
| Scoring guidance for another field | A contribution profile or a whole rubric | [Screening rubrics](docs/rubrics.md) |

Screening scores papers with a machine-learning rubric by default. An AI4Science profile ships as
[`paperglean/resources/plugins/ai4science.py`](paperglean/resources/plugins/ai4science.py); copy it
into `user/shared/plugins/` and add it to `screening.profiles` to use it.

A plugin is ordinary Python that runs with your privileges and can read your credentials. Install
only plugins whose code you have read or whose authors you trust. `paperglean check` lists every
loaded plugin, what it registered, and any credential it declares that is not set.

## Contributing

Contributions are welcome, from venue plugins to playbooks and core features. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, tests and where each kind of change
goes, and [SECURITY.md](SECURITY.md) to report a vulnerability.

## License

PaperGlean is available under the [MIT License](LICENSE).
