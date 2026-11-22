# Open and summarize cards

1. Run `paperflow web` (today in the profile's time zone), `paperflow web --date YYYY-MM-DD`, or `paperflow web --unread` (cards not marked read across dates), then run `paperflow cards --json` with the same options.
2. Give a brief chat summary: date or date range, total cards split into interest and explore, active profile topics covered (including **Other** for cards without an active topic), and unread count. Keep individual cards on the page.
   - `status: pending`: say the run is pending and check `paperflow status` for a running or failed job.
   - Finished with an empty list: say the run produced no cards.
   - Empty unread view: say all cards have been read.
3. If the browser did not open, give the user the printed URL. On a remote host, look up the user's port with `paperflow user list` so they can SSH-forward it and open the URL locally. On command failure, run `paperflow check` first.
4. If the user offers ratings or notes in chat, direct them to the page controls—all feedback is entered there.
5. For an extra round today, run `paperflow daily --extra` (once per requested round) to screen unscreened pool papers and append numbered cards to today without affecting the daily schedule or existing feedback. Open or refresh the page and summarize the added cards (`paperflow status` lists extra rounds under `recent_runs` with `job: extra`).
6. Use `paperflow cards --json` with the relevant view options to answer questions about a specific card.
