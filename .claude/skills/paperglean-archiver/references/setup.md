# Paper Archiver Setup

Read this when the archive script reports a missing token or an unpinned database, or when the user asks to set up archival.
Guide the user through the missing items, run the checks the host lets you run, and verify before archiving.

## Requirements

| Item | Needed for | Secret | Where it lives |
| --- | --- | --- | --- |
| `python3` and network access to `api.notion.com` | every Notion archive | no | the host; a sandboxed host must allow the connection |
| Notion integration token | every Notion archive | yes | the configuration file the storage file names (mode 600) |
| Archive database | every Notion archive | no | the user's Notion workspace, shared with the integration |
| Topics database | every Notion archive | no | the user's Notion workspace, shared with the integration |

A host without code execution, such as a chat without tools, cannot archive; say so.

## Token

1. The user creates an internal integration at `https://www.notion.so/profile/integrations` with the capabilities to read, update and insert content.
2. The user stores its token themselves in the configuration file the storage file names, as `{"token": "<token>"}` with file mode 600; the script reads the token from nowhere else, so each configuration file reaches one workspace.
   Never ask for the token in chat, print it, or write it anywhere yourself.
3. The user shares both databases with the integration from each database's menu, under Connections; until then the integration sees neither.

## Databases

`destinations.json`, beside this guide, names each profile's expected `database_title` for the archive and `topics_database_title` for the topics.
Run `python3 scripts/notion_archive.py setup` from this skill's folder, with the configuration option the storage file gives: it checks the token, finds each database by exact title among those shared with the integration, checks its properties and options, and pins both IDs in the configuration file.
When several databases share a title, or the user names other ones, pass their links with `--archive <link> --topics <link>`.

When the databases do not exist yet, the user creates them in Notion under a page of their choice:

1. The topics database, empty, with the properties Name (title), Scope (text), Aliases (text) and Source (url).
   Entries are added only through the topic flow of the archive contract, one confirmed entry at a time.
2. The archive database, with the properties and types in the Properties table of the archive contract, Topic being a relation to the topics database, and:
   - Classification options: `Theory`, `Method`, `Empirical analysis`, `Infrastructure`, `Computational method`, `Foundation model`, `Evaluation study`, `Resource`, `Biological discovery`;
   - the Status values listed under Controlled properties in the archive contract.

## Verify

Setup is complete when `setup` returns `"ok": true`; each item in its `problems` names the property or option to add.
Do not change other databases.
