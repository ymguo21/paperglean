# Deep-read marked papers

1. Run `paperglean deep-read list --json`. If the user names a day, add `--date YYYY-MM-DD` (for today's marks, use the current date in the profile's `schedule.timezone`). If empty, say so and stop.
2. For each paper, start a separate top-level Orca conversation in this repository with the same agent you are running as (Claude Code or Codex), using the item's `prompt` as the first message. The prompt invokes the `paperglean-deep-read` project skill and carries the language, card, card reference, and user ID. Ensure the user can open and continue the conversation.
3. After each conversation starts, run `paperglean deep-read done <ref>` and tell the user where to find it.
4. If you cannot launch new conversations, ask the user how to start the agent per paper and follow their instructions. Keep explanations in those conversations, and mark each done only after its conversation starts.

## Archive a deep read

When the user asks to archive a paper in its deep-read conversation, use the `paperglean-archive` project skill. It distills the explanation and discussion into a Markdown note and pipes the body to `uv run paperglean --user <user_id> deep-read archive <ref>`, using the user ID and card reference from the first message. PaperGlean adds the metadata from its database, saves SVG figures beside the note, and prints the path to share with the user.
