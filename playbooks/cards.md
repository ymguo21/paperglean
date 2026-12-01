# Open and summarize cards

1. Run `paperglean web` (today in the profile's time zone), `paperglean web --date YYYY-MM-DD`, or `paperglean web --unread` (cards not marked read across dates), then run `paperglean cards --json` with the same options.
2. Give a brief chat summary: date or date range, total cards split into interest and explore, active profile topics covered (including **Other** for cards without an active topic), and unread count. Keep individual cards on the page.
   - `status: pending`: say the run is pending and check `paperglean status` for a running or failed job.
   - Finished with an empty list: say the run produced no cards.
   - Empty unread view: say all cards have been read.
3. If the browser did not open, give the user the printed URL. On a remote host, look up the user's port with `paperglean user list` so they can SSH-forward it and open the URL locally. On command failure, run `paperglean check` first.
4. If the user offers ratings or notes in chat, direct them to the page controls—all feedback is entered there.
5. For an extra round today, run `paperglean daily --extra` (once per requested round) to screen unscreened pool papers and append numbered cards to today without affecting the daily schedule or existing feedback. Open or refresh the page and summarize the added cards (`paperglean status` lists extra rounds under `recent_runs` with `job: extra`).
   - For cards from one venue only, add `--quota interest.<venue>=N` (N Interest cards for each active topic, or for one topic with `--topic <topic_id>`) or `--quota explore.<venue>=N` (N Explore cards). Only that queue is filled; the profile is not changed. It needs today's daily run to have succeeded. If the venue has no papers in the pool yet (`paperglean ingest list`), ingest it first.
6. Use `paperglean cards --json` with the relevant view options to answer questions about a specific card. To explain why a card was recommended, use its `why` object: Interest topic rank within the venue pool, the closest seeds and rated cards (`neighbors`), the Explore `cluster` (adjacent or far, earlier ratings), and `screening.matches: false` when screening placed it outside the selecting topic. `recorded: false` marks older cards whose similar papers are computed from current ratings.
