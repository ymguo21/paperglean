# Deep-read marked papers

1. Run `paperflow deep-read list --json`. If the user names a day, add
   `--date YYYY-MM-DD`. For today's marks, use the current date in the
   profile's `schedule.timezone`. If the list is empty, say so and stop.
2. For each paper, start a separate top-level Orca conversation in this
   repository with the same agent you are running as (Claude Code or Codex).
   Use the item's `prompt` as the first message. It invokes the
   `paperflow-deep-read` project skill and supplies the language, card details,
   card reference and user ID. Make sure the user can open and continue the
   conversation.
3. After each conversation starts, run `paperflow deep-read done <ref>`.
   Tell the user where to find each paper's conversation.
4. If you cannot start new conversations, ask the user how they want to
   start the agent for each paper and follow their instructions. Keep the
   explanations in those conversations. Mark each paper done only after
   its conversation starts.

## Archive a deep read

When the user asks to archive a paper in its deep-read conversation, use the
`paperflow-archive` project skill. It distills the discussion into a Markdown
note and passes the body on stdin to
`uv run paperflow --user <user_id> deep-read archive <ref>`. Use the user ID and
card reference from the first message. PaperFlow adds the metadata and prints
the path to share with the user.
