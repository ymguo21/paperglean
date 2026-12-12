---
name: paperglean-archiver
description: >-
  Saves an explained paper, notes from its discussion and any idea card as a Markdown note in the PaperGlean user's archive, and in their Notion workspace when they set one up, verbatim and with a verified result.
  Use when asked to save or archive the paper in a PaperGlean deep-read conversation; an idea card without an explained paper is filed under its key paper as a placeholder.
---

# PaperGlean Archiver

Write to the user in English, even when they write in Chinese; when they ask for another language, or the archived work is not in English, follow [the output language contract](references/output-language.md).

Copy finished Paper Reading work into the archive: a Notion page, a Markdown note, or both.
The archive request authorizes the writes to those destinations; a preview request ends after the plan.
Never rewrite, summarize, translate or re-judge the explanation or the idea card: the only text you write is the discussion notes.

[`scripts/notion_archive.py`](scripts/notion_archive.py) does every deterministic step: format conversion, figures, note and page writes, and verification.
Run it with `python3` and work from the JSON it prints.
[Storage](references/storage.md) owns where the archive and the topic pool live, and the options each command takes for them; read it before the first command.
When the script reports a missing token or an unpinned database, follow [setup](references/setup.md); [destinations.json](references/destinations.json) names each Notion profile's databases.

## Select

- **Explanation:** the latest complete explanation as [the explanation contract](references/explanation-contract.md) defines it.
  When the conversation explains several papers and the request names none, ask which; without a complete explanation, write nothing and say one is needed first, unless only an idea card is to be filed.
- **Idea card:** the latest merged version of [the idea card](references/idea-card.md) in the conversation, the one with a plain version number such as `v3`; a candidate version such as `v3-B` only when the user names it.
  When the conversation holds several distinct ideas and the request names none, ask which.
- **Discussion notes:** what the discussion after the selected explanation established about the paper, under the rules of [the archive contract](references/archive-contract.md), including any score the user gave.

## Archive

Put temporary files in a session subfolder of the workspace's `.agent-tmp/`, keeping it untracked (create `.agent-tmp/.gitignore` containing `*` if the folder is new).

1. Write the archive file once: the explanation verbatim from its `**Paper:**` line through `## Where to Go Next`, then `## Discussion notes` when there are notes.
   Keep `::orca-visual` lines, Mermaid blocks, image links and `Figure:` captions exactly as they are; the script converts them.
   With a card, write it to a second file as `### <Field>` sections in card order, each field's content verbatim.
2. Run `python3 <this skill's folder>/scripts/notion_archive.py plan <file> [--card <card file>]` with the options storage gives.
   For a card without an explained paper, pass `--card` with `--placeholder-title`, `--venue`, `--year` and `--pdf-url` for the key paper chosen and verified under the archive contract.
   Fix any `errors` in the file and plan again; mention `warnings` in the report.
3. Decide from the plan's summary:
   - **Topic:** choose the entry under the archive contract's Topic rules, from the pool storage names, and propose a new entry when none fits.
   - **Earlier archives:** when `duplicates` is not empty, name them and ask whether to update one or create a new page, warning that an update replaces the page's body and properties; when `note_exists` is true, ask whether to replace the note.
   Ask the topic and earlier-archive questions together in one message, and write nothing until the user answers.
4. Run `python3 <this skill's folder>/scripts/notion_archive.py commit <plan file>` with the decisions: the topic options storage gives, `--update <page id>` or `--new` for an earlier page, and `--replace-note` for an earlier note.
   When `commit` fails or reports `problems`, run the same command again once: it resumes from the steps already written and never creates a second page.

Report the page URL and the note path, its Title, Topic, Score and Status, the number of discussion notes and figures, any warning, and any placeholder choice.
Success requires `"ok": true` from `commit`; otherwise report the error or problems as an actionable failure.
