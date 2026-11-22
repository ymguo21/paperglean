# PaperFlow

PaperFlow is a personal paper feed run by your coding agent. Every day it picks
the papers worth your time from arXiv, conferences, and journals, and writes a
short reading card for each one. You read and rate the cards on a local web
page, and your interest ratings shape the next day's ranking.

## How it works

- **One local pool.** arXiv is fetched daily. Conferences such as ICLR or
  NeurIPS, and journals such as JMLR, are added when you ask.
- **Ranking by interest.** Each research topic has a small classifier trained on
  embeddings of your seed papers and, over time, your ratings.
- **Exploration.** A separate queue brings in papers outside your topics.
- **Quality screening.** An LLM reads the abstract, outline, introduction and
  available conclusion for each candidate. Cards show a plain-language gist, followed by
  the problem, idea, contribution and quality score. Select the quality score
  to see its reason. The contribution type
  guides the originality and significance ratings, and a table converts those
  ratings to the base score. The LLM adjusts for soundness and clarity, then
  applies any matching research preference. Major soundness concerns cap the
  score at 2. PaperFlow extracts the sections from arXiv HTML or the paper's PDF.
- **Reading and feedback.** The agent opens the card page and summarizes the
  batch. Each card shows one of your active topics or **Other**. Rate interest
  and quality and leave notes on the page. The right-hand profile panel shows
  reading progress, per-topic counts and mean interest, quality alignment, your
  preferences, the paper pool size and the latest daily run. The agent follows
  the [playbooks](playbooks/) to build your profile and manage topics and venues.

Everything is stored on your machine: one SQLite database under `user/`.

## Quick start

You need Python 3.12, [uv](https://docs.astral.sh/uv/), an LLM provider that
supports the OpenAI Responses API, and a Gemini API key for embeddings.

```sh
git clone REPOSITORY_URL paper-flow && cd paper-flow
uv sync
cp user/.env.example user/.env
```

Fill in `user/.env`. The template provides an example LLM model ID, endpoint defaults,
and an embedding model.

| Variable | Value |
|---|---|
| `LLM_API_KEY` | Key for your LLM provider |
| `LLM_MODEL` | Required. Model ID from your LLM provider |
| `LLM_BASE_URL` | Responses API base URL for your LLM provider. Defaults to the OpenAI API |
| `EMBED_API_KEY` | Gemini key from [Google AI Studio](https://aistudio.google.com/apikey) |
| `OPENREVIEW_USERNAME`, `OPENREVIEW_PASSWORD` | Optional. Your [OpenReview](https://openreview.net) account, needed to ingest OpenReview conferences |
| `S2_API_KEY` | Optional. A [Semantic Scholar](https://www.semanticscholar.org/product/api) key for seed research and the last fallback in seed title resolution |

Then open your agent in the repository and say **"Set up PaperFlow."** The agent
checks the setup, builds your research profile and seed papers with you, runs the
first day, and installs the daily schedule.

## Day to day

Talk to the agent:

- "Show me today's cards."
- "Open my unrated cards."
- "Add ICLR 2027" or "Refresh JMLR."
- "Add a topic on model merging."
- "Calibrate the quality scores."

You can also open the page with `uv run paperflow web`. For a remote machine,
forward its port with `ssh -L 58371:127.0.0.1:58371 user@host` and open the printed URL locally.

The [agent guide](AGENTS.md) lists the playbooks and CLI commands. Your profile,
credentials, and data live in `user/`, which git ignores. Set `PAPERFLOW_USER_DIR`
to keep them somewhere else.

## License

PaperFlow is available under the [MIT License](LICENSE).
