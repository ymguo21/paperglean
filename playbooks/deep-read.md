# Deep-read marked papers

1. Run `paperflow deep-read list --json`. If the user names a day, add
   `--date YYYY-MM-DD`. For today's marks, use the current date in the
   profile's `schedule.timezone`. If the list is empty, say so and stop.
2. For each paper, use the host's new-conversation command or your agent's
   CLI to start a separate top-level conversation with the item's `prompt`
   as its first message. Use the same agent you are running as and make sure
   the user can open and continue the conversation.
3. After each conversation starts, run `paperflow deep-read done <ref>`.
   Tell the user where to find each paper's conversation.
4. If you cannot start new conversations, ask the user how they want to
   start the agent for each paper and follow their instructions. Keep the
   explanations in those conversations. Mark each paper done only after
   its conversation starts.
