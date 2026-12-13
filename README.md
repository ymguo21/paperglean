# PaperGlean

[![CI](https://github.com/ymguo21/paperglean/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ymguo21/paperglean/actions/workflows/ci.yml)

**Hundreds of new papers a day. PaperGlean finds the few that matter to *your* research, screens
them past the abstract, and hands the best to your coding agent for a deep read.**

Keeping up with a field is a second job. Keyword alerts can't tell your topic from its neighbours,
abstracts oversell, recommenders keep serving more of the same without saying why, and reading one
paper properly means juggling PDFs, chats and notes. PaperGlean turns that into one loop that runs
on its own every morning and that you shape just by talking to your coding agent. Your paper pool,
ratings and notes stay on your machine.

![Today's Cards on the local reading page](docs/images/cards.png)

## One loop, end to end

![How PaperGlean works](docs/how-it-works.png)

1. **Collect.** New arXiv preprints arrive every day in the categories you choose (q-bio ones
   included), from the daily feeds your profile lists. Accepted papers
   from conferences (ICLR, NeurIPS, ICML, COLT) and journals (JMLR, Nature Machine Intelligence, and
   through PubMed Nature Methods, Nature Biotechnology, Nature Genetics, Genome Biology, Cell Systems and
   Nature Communications) join the same local pool whenever you ask.
2. **Choose, along two paths.** The **Interest path** stays inside your topics: each topic learns
   from its seed papers which papers in the pool belong to it. The **Explore path** looks beyond
   them, at accepted conference and journal papers outside your topics, mapped into research
   clusters. Both paths pick one paper at a time,
   by the same three principles:
   - **Interest.** Your ratings on either path teach PaperGlean what you enjoy. It leans toward
     papers like the ones you rated highly while keeping room for the rest, and it checks its
     predictions against your own ratings, topic by topic, before relying on them. Ratings never
     shrink a topic.
   - **Diversity.** Each pick is the paper that best covers what your recent cards, from either
     path, leave out, so you don't get one more of a line you have just seen.
   - **Quality.** Before reading anything, PaperGlean ranks each paper within its conference
     edition, orals first, then spotlights, then the rest, each by reviewer rating, and gives
     journals a quality you can tune. Explore considers only about the top tenth of each
     conference edition. You decide whether diversity or quality comes first, or how to balance
     the two.
3. **Screen.** PaperGlean fetches the paper and reads its abstract, outline, introduction and
   conclusion, without seeing its authors, venue or reviews. It judges a machine-learning paper
   against the top ML venues and a single-cell, genomics or other biology paper against the field's
   top journals, explaining the biology for an ML reader. It writes a short gist of what the paper
   does and why it matters, a **Background / Idea / Result / Evidence** account of where earlier
   work gets stuck, how the paper gets past it, what came of it and what that rests on, and a
   **Quality** score from 1 to 5 with its reasons, judged against your own quality preferences for
   that kind of paper. A paper under your quality bar, or
   one that touches something you never want to see, is never shown. One that passes becomes a card
   at once, so the next pick already takes it into account.
4. **Read, rate and see where you stand.** Cards appear on a local reading page. Rate interest and
   quality, mark what you've read, and click a score to see why a paper was recommended. The
   **Map** shows how much of each topic, and of the field beyond it, your recent cards cover.
   Every rating shapes what you see next and sharpens your quality bar.
5. **Deep-read and keep.** Mark a card **Deep read** and your agent opens a full-paper
   conversation that explains the paper, checks its main claim, answers your questions and audits
   the evidence when you ask. Say *"Archive this"* to save the explanation, your discussion notes
   and any idea it sparked as a Markdown note, and in your own Notion workspace once you set one up
   ([how](#deep-reading-and-archiving)).

How the two paths choose is described in [Attributes](docs/development/attributes.md) and
[The daily pipeline](docs/development/pipeline.md).

Along the way, your agent can also search Semantic Scholar, OpenAlex, OpenReview and arXiv, follow
citations and fetch any paper's full text and figures with the same tools.

## See what you've covered

The **Map** answers the question a feed never does: *what am I still missing?*

Inside a topic, your recent cards form a tree, and each paper of the topic hangs from its nearest
card at its true distance. A line means a card already covers that paper. Papers with no line are
the gaps your next picks go after. Three bars show how much of the topic you cover, and how much of
its top 30% by quality and by your interest. Click a bar to see only those papers.

![A topic on the Map: cards, the papers they cover, and the gaps](docs/images/map-topic.png)

Beyond your topics, **Explore** lays out the research clusters of the conferences and journals you
follow. A pie shows how much you would like a cluster, its size how likely its papers are to be of
high quality, and a ring how much of it your recent cards cover. Switch to **Principles** to plot the same
clusters by quality and interest.

![Explore on the Map: research clusters by interest, quality and coverage](docs/images/map-explore.png)

## Make it yours

Tell your agent what you want and it edits your profile and settings, showing each change for
your approval first. No YAML by hand.

| Shape | What you can change |
|---|---|
| **What you follow** | Topics, each defined by a description and seed papers the agent finds and verifies with you; constraints for work you never want to see; arXiv categories |
| **How much you see** | For each topic, how many arXiv and published papers a day, and the conferences and journals to pick the published ones from; Explore cards per venue or per set of venues, or Explore off; extra rounds on demand |
| **What counts as good** | Your quality bar and written preferences for ML and for biology papers, calibrated against your own ratings and deep-read scores, for each kind separately; how a journal compares with the top ML conferences; how deep into each conference Explore reaches |
| **How cards are chosen** | Diversity first, quality first or a balance of the two, for both paths at once; how strongly your Interest steers the picks; how long a card counts as recent; how many papers a slot may try |
| **Your field** | Built-in profiles for machine learning and for AI in biology (single-cell, genomics), another field's profile as a plugin, or your own rubric |
| **Your sources** | Any conference or journal, other daily feeds, full-text sources and search indexes, each a small plugin |
| **Your stack** | Your LLM provider, the Gemini embedding model, Markdown notes with or without your Notion workspace, your own deep-read and archive skills, English or Chinese output, and the daily time and timezone |

Not sure where to start? Ask *"What settings can I tune?"*, or *"Find emerging interests"* to
turn the clusters you keep rating highly into new topics. *"Is PaperGlean healthy?"* runs
`paperglean health`, which lists what needs your attention and what to do about it.

## Quick start

You need [uv](https://docs.astral.sh/uv/), which installs the Python PaperGlean runs on (3.12) for
you, an LLM provider that supports the OpenAI Responses API, and a Gemini
API key for embeddings. Other LLM protocols are covered under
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
| `LLM_API_KEY` | Required. Key for your LLM provider |
| `LLM_MODEL` | Required. Model ID from your LLM provider |
| `LLM_BASE_URL` | Required. Responses API base URL for your LLM provider; the template has the OpenAI API |
| `EMBED_API_KEY` | Required. Gemini key from [Google AI Studio](https://aistudio.google.com/apikey) |
| `EMBED_MODEL` | Optional. Gemini embedding model; the template has `gemini-embedding-001`. Changing it re-embeds your paper pool over the next runs |
| `EMBED_BASE_URL` | Optional. Gemini API base URL, or a relay for it; the template has Google's endpoint |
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
| **Read today's cards** | *"Show me today's cards."* | Opens the Cards page and summarizes today's batch by topic and queue in chat. |
| **Deep-read marked papers** | *"Deep-read the papers I marked today."* | Starts a separate conversation for each marked paper so you can ask follow-up questions. |
| **Archive a deep read** | *"Archive this."* in the paper's deep-read conversation | Saves the explanation verbatim with your discussion notes and any idea card as a Markdown note, and as a Notion page once you set one up, under one of your profile's topics. |
| **Get another round today** | *"Give me another round of papers today."* / *"Add two more rounds today."* | Runs `paperglean daily --extra`, which picks and screens more papers on both paths and appends the new cards to today's page. The daily schedule is unaffected. |
| **Add venues to the pool** | *"Add ICLR 2026 to my pool."* / *"Refresh JMLR."* | Ingests accepted conference papers (one of the latest editions) or journal articles, maps decisions to tiers, and embeds them. Other venues can be added as small plugins. |
| **Find emerging interests** | *"Find emerging interests."* | Groups the cards you liked or marked for deep reading outside your topics into candidate topics, shows what each would bring, and helps turn one into a topic. On the next run, the earlier **Other** cards that belong to the new topic move under it. |
| **Manage research topics** | *"Add a topic on model merging."* / *"Refine my in-context learning topic."* / *"Retire this topic."* | Researches and verifies seed papers, then updates your profile after your confirmation. |
| **Calibrate quality screening** | *"Calibrate the quality scores."* | Compares Quality with your own scores, shows the calibration fitted from them, lists disagreements, and suggests a `tau_q` threshold or preference changes. |
| **See what a topic holds** | *"Why did my model merging topic get no cards today?"* | Reports each topic's Members, how many are still unread, its recent cards, what the latest run screened and published, and why a slot stayed empty. |
| **Understand or tune settings** | *"What settings can I tune?"* / *"Show more arXiv papers and raise the quality bar."* | Explains your quotas, quality bar, and selection settings, and applies the edits you confirm. |

### Deep reading and archiving

Deep-read conversations use the two skills that ship in `.claude/skills/`: `paperglean-explainer`
explains the paper and checks its main claim, and `paperglean-archiver` keeps it. Saying
*"Archive this"* saves a Markdown note in `user/<user_id>/archive/`, named after the paper's title:
the explanation verbatim, your discussion notes and any idea card, with the figures drawn in the
conversation saved beside it. The note is filed under one topic from your profile. When none fits,
the agent proposes a new topic, which joins your profile unfollowed (`active: false`) once you
accept it, so your daily cards do not change.

To file deep reads in your own Notion workspace as well:

1. Create an internal integration at
   [notion.so/profile/integrations](https://www.notion.so/profile/integrations) that can read,
   update and insert content.
2. Save its token in `user/<user_id>/notion.json` as `{"token": "<token>"}` and run
   `chmod 600 user/<user_id>/notion.json`. Keep the token out of chat: the agent never asks for it
   or prints it.
3. Tell your agent *"Set up Notion archiving."* It lists the archive and topics databases to
   create; once you share them with the integration, it finds them and records their IDs in the
   same file.

From then on, *"Archive this"* also creates a Notion page. To explain or archive with other skills,
name them under `deep_read` in `user/<user_id>/settings.yaml`.

### Using the reading page directly

- Open the page with `uv run paperglean --user alice web`, adding `--date YYYY-MM-DD` for another day or
  `--unread` for every unread card. Cards are at `/card` and the Map at `/map`; `/` opens Cards for now.
- On the **Map**, a topic is a tree of your recent cards with each of its papers (Members) hung from the
  nearest card; every line has its true length at one scale. A line joins a covered Member to the card that
  covers it, so a Member without a line is not covered yet. The three Coverage bars count all Members, the
  High Quality ones (top 30% by Quality percentile) and the High Interest ones (top 30% by Interest); click
  one to show only that group, with its cards framed in the bar's colour. Explore shows each cluster's
  Interest, High Quality probability (the chance that one of its papers is in the top 30% by Quality
  percentile) and covered share, on the map or on the Principles plot.
- Hover a point for its values, drag it to turn it around its card, and select it for details. A card's
  panel takes your Interest, Quality and note, as on the Cards page, and each card links to its place on
  the Map. Hover or click a bar or the legend's "?" for its explanation.
- On a remote machine, look up the user's port with `uv run paperglean user list`, forward it with `ssh -L PORT:127.0.0.1:PORT user@host`, and open the printed URL locally.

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
  including the web port, seed proposals, `archive/` for deep-read notes, an
  optional `notion.json` for Notion archiving, and `data/` for the database, the Membership Model
  and Interest reports, and logs.
- `user/shared/` holds provider credentials in `.env`, the OpenReview token
  cache, the embedding cache, `venues.sqlite3` for conference and journal
  records, shared pacing locks for paper sources, and `plugins/` for your own
  plugins. Each reader ingests into their own paper pool. Readers can reuse
  conference records and edition lookups for 24 hours and matching journal
  searches for 6 hours. Use `paperglean ingest <id> --refresh` to fetch again.
  arXiv and other feeds are fetched separately for each reader.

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
| A conference or journal | A venue plugin, often two lines for OpenReview, PMLR, Crossref or PubMed venues | [Plugins](docs/plugins.md) |
| A source collected every day, like arXiv | A feed plugin | [Plugins](docs/plugins.md#feeds) |
| Another place to find a paper's PDF or text | A full-text fetcher | [Plugins](docs/plugins.md) |
| Another index for `paperglean paper search` | A search source | [Plugins](docs/plugins.md#search-sources) |
| An LLM provider that does not speak the Responses API | An LLM backend | [LLM backends](docs/llm-backends.md) |
| Scoring guidance for another field | A contribution profile or a whole rubric | [Screening rubrics](docs/rubrics.md) |

Screening offers two built-in contribution profiles, `ml` and `ai4bio`, and the model picks one for
each paper. A plugin profile adds another field's contribution types, calibration and card rules;
add it to `screening.profiles` to use it.

A plugin is ordinary Python that runs with your privileges and can read your credentials. Install
only plugins whose code you have read or whose authors you trust. `paperglean check` lists every
loaded plugin, what it registered, and any credential it declares that is not set.

## Contributing

Contributions are welcome, from venue plugins to playbooks and core features. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, tests and where each kind of change
goes, and [SECURITY.md](SECURITY.md) to report a vulnerability.

## License

PaperGlean is available under the [MIT License](LICENSE).
