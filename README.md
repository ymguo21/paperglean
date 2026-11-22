# PaperFlow

PaperFlow is a local, personal research feed operated by your coding agent.
Every day it pulls new papers from arXiv, conferences, and journals, ranks them
against your research interests, screens the best candidates using full-text
sections, and presents short reading cards on a local web page. Your ratings
shape the next day's ranking and the quality calibration.

## How it works

![How PaperFlow works](docs/how-it-works.jpg)

1. **One local paper pool per user.** arXiv categories are fetched every day. Accepted
   conference papers (ICLR, NeurIPS, ICML, COLT) and journal articles (JMLR,
   Nature Machine Intelligence) join the same pool when you ask. Metadata,
   embeddings, screenings, and feedback live in one SQLite database under
   `user/<user_id>/data/`.
2. **Interest ranking and exploration.** Each active topic has a small
   embedding classifier trained on your seed papers and, over time, your
   interest ratings. A separate **Explore** queue brings in work outside your
   topics. You can turn either path off in your profile.
3. **Section extraction and quality screening.** PaperFlow extracts the
   outline, introduction, and conclusion from arXiv HTML or the paper's PDF.
   An LLM writes a plain-language **gist** and a **Problem / Idea /
   Contribution** breakdown, then gives a **1–5 quality score** with a reason.
   The score is guided by the contribution type and your research preferences,
   and major soundness concerns cap it at 2.
4. **Reading page and feedback.** Read the cards on a local page with Light,
   Warm, and Dark themes. Mark cards **Read** to track progress, rate
   **Interest** and **Quality** (1–5), or leave notes. Interest ratings retrain
   the next day's topic classifiers; quality ratings measure agreement with the
   screener. Use **Deep read** to mark papers you want to discuss with your agent
   in separate conversations.

## Quick start

You need Python 3.12, [uv](https://docs.astral.sh/uv/), an LLM provider that
supports the OpenAI Responses API, and a Gemini API key for embeddings.

```sh
git clone REPOSITORY_URL paper-flow && cd paper-flow
uv sync
mkdir -p user/shared
cp user/.env.example user/shared/.env
uv run paperflow user add alice
```

Replace `alice` with your user ID, or have the agent create the user during
setup. Fill in `user/shared/.env`. The template provides an example LLM model
ID, endpoint defaults, and an embedding model.

| Variable | Value |
|---|---|
| `LLM_API_KEY` | Key for your LLM provider |
| `LLM_MODEL` | Required. Model ID from your LLM provider |
| `LLM_BASE_URL` | Responses API base URL for your LLM provider. Defaults to the OpenAI API |
| `EMBED_API_KEY` | Gemini key from [Google AI Studio](https://aistudio.google.com/apikey) |
| `OPENREVIEW_USERNAME`, `OPENREVIEW_PASSWORD` | Optional. Your [OpenReview](https://openreview.net) account, needed to ingest OpenReview conferences |
| `S2_API_KEY` | Optional. A [Semantic Scholar](https://www.semanticscholar.org/product/api) key for seed research and the last fallback in seed title resolution |

Then open your coding agent in the repository and say **"Set up PaperFlow."**
The agent checks your setup, researches seed papers and builds your research
profile with you, runs the first batch, and installs the daily schedule.

## Working with your agent

You operate PaperFlow by talking to your coding agent. It follows the
[playbooks](playbooks/) and shows a diff for your confirmation before editing
`user/<user_id>/profile.yaml`.

| What you want to do | What to say to your agent | What happens |
|---|---|---|
| **Read today's cards** | *"Show me today's cards."* | Opens the card page and summarizes today's batch by topic and queue in chat. |
| **Deep-read marked papers** | *"Deep-read the papers I marked today."* | Starts a separate conversation for each marked paper so you can ask follow-up questions. |
| **Get another round today** | *"Give me another round of papers today."* / *"Add two more rounds today."* | Runs `paperflow daily --extra` to screen fresh papers from the pool and append new cards to today's page. The daily schedule is unaffected. |
| **Add venues to the pool** | *"Add ICLR 2027 to my pool."* / *"Refresh JMLR."* | Ingests accepted conference papers or journal articles, maps decisions to tiers, and embeds them. |
| **Manage research topics** | *"Add a topic on model merging."* / *"Refine my in-context learning topic."* / *"Retire this topic."* | Researches and verifies seed papers, then updates your profile after your confirmation. |
| **Calibrate quality screening** | *"Calibrate the quality scores."* | Compares the LLM's quality scores with yours, lists disagreements, and suggests a `tau_q` threshold or preference changes. |
| **Understand or tune settings** | *"What settings can I tune?"* / *"Show more arXiv papers and raise the quality bar."* | Explains your quotas, quality bar, and ranking settings, and applies the edits you confirm. |

### Using the reading page directly

- Open the page with `uv run paperflow --user alice web`, adding `--date YYYY-MM-DD` for another day.
- On a remote machine, look up the user's port with `uv run paperflow user list`, forward it with `ssh -L PORT:127.0.0.1:PORT user@host`, and open the printed URL locally.

## Data and configuration

PaperFlow stores local files under `user/` by default. Set `PAPERFLOW_HOME` to
use another directory. Git tracks the templates in `user/` and ignores
the local files.

- `user/<user_id>/` contains your `profile.yaml`, optional `settings.yaml`
  including the web port, seed proposals, and `data/`. The database, gate
  reports, and logs live in `data/`.
- `user/shared/` holds provider credentials in `.env`, the OpenReview token
  cache, the embedding cache, and the arXiv rate limiter.

Select a user with `--user <user_id>` or set `PAPERFLOW_USER`. The option takes
precedence, and PaperFlow selects the only user automatically when neither is
set. Users sharing one OS account can access each other's directories and data.
See [AGENTS.md](AGENTS.md) for the CLI reference and playbook map.

## License

PaperFlow is available under the [MIT License](LICENSE).
