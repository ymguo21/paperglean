# Open and summarize cards

1. Run `paperflow web` for today's cards in the profile's time zone,
   `paperflow web --date YYYY-MM-DD` for a requested date, or
   `paperflow web --unread` for cards not marked read across dates. Then run
   `paperflow cards --json` with the same view options.
2. Give a short chat summary with the date or date range, the total cards split
   into interest and explore, the active profile topics covered (including
   **Other** for cards without an active topic), and how many cards are unread.
   Keep individual cards on the page. For `status: pending`,
   say the run is pending and check `paperflow status` for a running or failed
   job. If the run finished with an empty list, say it produced no cards. For
   an empty unread view, say that every card has been read.
3. If the browser could not open, give the user the URL printed by the command.
   For a remote machine, look up the user's port with `paperflow user list`.
   The user can forward that port with SSH and open the
   printed URL locally. If a PaperFlow command fails, run `paperflow check`
   first and use its diagnostics.
4. If the user gives ratings or a note in chat, direct them
   to the controls on the page. All feedback is entered by the user there.
5. If the user asks for more papers today (an extra round), run
   `paperflow daily --extra` (repeated once per requested round). This screens
   a fresh batch from unscreened papers in the pool and appends new numbered
   cards to today's date without disrupting the normal daily schedule or
   overwriting existing feedback. Then open or refresh the card page and
   summarize the newly added cards. `paperflow status` lists extra rounds
   under `recent_runs` with `job: extra`.
6. Read `paperflow cards --json` with the relevant view options when answering
   a question about a specific card.
