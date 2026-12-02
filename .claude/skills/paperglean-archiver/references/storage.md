# Storage

This file owns where PaperGlean keeps the archive and the topic pool, and the script options that reach them.

The conversation's first message names the user ID; when the conversation names none, ask which user it is.
`<home>` below is the absolute path of that user's folder: `user/<user_id>/` in the PaperGlean repository, or `$PAPERGLEAN_HOME/<user_id>/` when `PAPERGLEAN_HOME` is set.
Write it out in full in every option, because setup runs from the skill's folder.

## Destinations

Every archive is a Markdown note in `<home>/archive/`: plan with `--markdown <home>/archive`.
It is also a Notion page when `<home>/notion.json` exists: pass `--config <home>/notion.json` before every command, so the page goes to this user's own workspace.
Without that file, plan with `--no-notion` as well, and never use another configuration file.
The Notion database titles are those of the default profile in `destinations.json`.

## Topic pool

The pool is the `topics` list in `<home>/profile.yaml`: each entry's `name`, its `description` as the Scope, and its optional `aliases` and `source`.
Choose among all entries, followed (`active: true`) or not, under the archive contract's Topic rules.

Add a new entry to the profile only after the user accepts it: a unique `id` in the style of the existing ones, the `name`, a `description` that states its scope, `aliases` and `source` when known, and `active: false` with no seeds, because a topic is followed only when the user asks.
When the user agrees to add the `**Topic:**` value to an entry's aliases, add it to that entry's `aliases`.
Show the diff of every profile change, write it only on confirmation, then run `uv run paperglean --user <user_id> check`; change no other part of the profile.

Commit with `--topic-name <name>` for the chosen entry, with `--scope <description>` and any `--aliases <list>` and `--source <url>` taken from the entry; in Notion this links the topics entry of that name, or creates it.
Commit with `--no-topic` when the value is `Unknown`.
