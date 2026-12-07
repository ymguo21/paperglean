# Deep-read marked papers

1. Run `paperglean deep-read list`. If the user names a day, add `--date YYYY-MM-DD` (for today's marks, use the current date in the profile's `schedule.timezone`). If empty, say so and stop.
2. For each paper, start a separate top-level Orca conversation in this repository with the same agent you are running as (Claude Code or Codex), using the item's `prompt` as the first message. The prompt names the skills set in `deep_read` (by default the `paperglean-explainer` and `paperglean-archiver` project skills) and carries the language, card, card reference, and user ID. Ensure the user can open and continue the conversation.
3. After each conversation starts, run `paperglean deep-read done <ref>` and tell the user where to find it.
4. Each prompt also tells the conversation to record the paper's score with `paperglean deep-read score <ref> <1-5> --reason "..."` when it gives one, again when the score changes, and with `--by reader` when the user gives their own. These scores calibrate Quality and weigh more than a Quality rating on a card. A later score replaces the earlier one; the agent's score never replaces one the user gave.
5. If you cannot launch new conversations, ask the user how to start the agent per paper and follow their instructions. Keep explanations in those conversations, and mark each done only after its conversation starts.

## Archive a deep read

When the user asks to archive a paper in its deep-read conversation, use the archive skill the first message names (`paperglean-archiver` by default). It copies the latest complete explanation verbatim, adds the discussion notes (Correction, Insight and Score items) and any idea card, and files the paper under one topic from the user's `profile.yaml`: an existing topic, followed or not, or a new one the user accepts, which is added with `active: false` after the user confirms the profile diff. It always writes a Markdown note to `user/<user_id>/archive/`, with SVG figures beside it, and also files the paper in the user's own Notion workspace when `user/<user_id>/notion.json` exists. An earlier note or Notion page is replaced only after the user confirms.

To set up Notion archiving for a user, follow the archive skill's setup guide with `--config user/<user_id>/notion.json`: the user creates an integration in their own workspace and writes its token into that file themselves (mode 600). Never ask for the token or print it.

## Use other skills

`deep_read.explain_skill` and `deep_read.archive_skill` in `user/<user_id>/settings.yaml` choose the skills each user's deep-read conversations are told to use, for example a personal explainer. An explain skill works with `paperglean-archiver` when it writes the same layout: the header lines (`**Paper:**`, `**Authors:**`, `**Version:**`, `**Type:**`), the seven headings in order, and the `**Score:**` line. Another archive skill uses the profile's topics and the user's archive folder only if it is written for them. A conversation already started keeps the skills its first message names.

To hide the project skills from Claude Code on this machine, for every user of this checkout, add `"skillOverrides": {"paperglean-explainer": "off", "paperglean-archiver": "off"}` to `.claude/settings.local.json` (untracked); `"user-invocable-only"` keeps them available as `/paperglean-explainer` and `/paperglean-archiver`. Do this only when every user's `deep_read` settings name other skills.
