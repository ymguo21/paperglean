# Deep-read marked papers

1. Run `paperglean deep-read list --json`. If the user names a day, add `--date YYYY-MM-DD` (for today's marks, use the current date in the profile's `schedule.timezone`). If empty, say so and stop.
2. For each paper, start a separate top-level Orca conversation in this repository with the same agent you are running as (Claude Code or Codex), using the item's `prompt` as the first message. The prompt names the skills set in `deep_read` (by default the `paperglean-deep-read` and `paperglean-archive` project skills) and carries the language, card, card reference, and user ID. Ensure the user can open and continue the conversation.
3. After each conversation starts, run `paperglean deep-read done <ref>` and tell the user where to find it.
4. If you cannot launch new conversations, ask the user how to start the agent per paper and follow their instructions. Keep explanations in those conversations, and mark each done only after its conversation starts.

## Archive a deep read

When the user asks to archive a paper in its deep-read conversation, use the archive skill the first message names (`paperglean-archive` by default). It copies the latest complete explanation verbatim, adds `## Discussion notes` (Correction, Insight and Score items) and any `## Idea card`, and pipes the note to `uv run paperglean --user <user_id> deep-read archive <ref>`, using the user ID and card reference from the first message. PaperGlean checks the layout, adds frontmatter from its database and the explanation's header and score, saves SVG figures beside the note, and prints the path to share with the user. It refuses to overwrite an existing note unless `--replace` is passed, which the skill does only after the user confirms.

## Use other skills

`deep_read.explain_skill` and `deep_read.archive_skill` in `user/<user_id>/settings.yaml` choose the skills each user's deep-read conversations are told to use, for example a personal explainer, or an archiver that files the paper in Notion instead of `user/<user_id>/archive/`. An explain skill works with `paperglean-archive` when it writes the same layout: the header lines (`**Paper:**`, `**Authors:**`, `**Version:**`, `**Type:**`), the seven headings in order, and the `**Score:**` line. A conversation already started keeps the skills its first message names.

To hide the project skills from Claude Code on this machine, for every user of this checkout, add `"skillOverrides": {"paperglean-deep-read": "off", "paperglean-archive": "off"}` to `.claude/settings.local.json` (untracked); `"user-invocable-only"` keeps them available as `/paperglean-deep-read` and `/paperglean-archive`. Do this only when every user's `deep_read` settings name other skills.
