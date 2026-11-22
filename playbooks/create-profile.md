# Create a research profile

1. Read [`user/alice.example/profile.yaml`](../user/alice.example/profile.yaml)
   and use its fields and defaults as the starting point. If
   `user/<user_id>/profile.yaml` exists, work from its current contents. Keep the
   draft separate until the user approves the diff.
   Ask which paths the user wants. Interest ranks papers by topic, and Explore
   adds journal and conference papers beyond the topic ranking. Record both
   choices under `paths` and keep at least one path on.
2. Ask which research topics the user wants to follow. Explore-only profiles
   can use `topics: []`. For each topic in turn,
   ask what problems and methods belong, what adjacent work should be left out,
   and whether any papers define the boundary. Draft a display `name`, a
   `description` with concrete inclusion boundaries, and a stable unique `id`.
   Keep existing IDs. Set new topics to `active: true` and start with
   `weight: 1.0`. Use the global gate defaults unless the user wants to tune
   a topic.
3. Ask which work they never want on a card, and record those hard exclusions in
   `negative_constraints`. Ask what makes a contribution strong or weak in
   their field. Use the example's `quality_preferences.prefer` and `avoid` as
   conversation starters and keep the preferences the user endorses.
4. Ask about card language, volume, and the minimum acceptable quality score.
   Offer the following defaults.

   | Field | Default |
   |---|---|
   | `output_language` | `en` (English) or `zh` (Simplified Chinese) |
   | `quotas.interest` | arXiv 5, journal 5, conference 10 |
   | `quotas.explore` | journal 5, conference 5 |
   | `tau_q` | 3 out of 5 |

5. Recommend `arxiv_categories` based on the agreed topics. For ML and learning
   theory, start with `cs.LG`, `cs.AI`, and `stat.ML`. Cross-listed submissions
   are included. For single-cell topics, explain that this already picks up
   relevant `q-bio` papers cross-listed into the selected categories. Recommend
   adding a relevant `q-bio` category if the user also wants papers outside
   those cross-lists. Explain how each proposed category serves the profile.
6. Ask when the user wants cards and which time zone to schedule in. arXiv
   normally announces papers at 20:00 US Eastern, Sunday through Thursday.
   Convert that time into the user's time zone, allow a buffer after the
   announcement, and record the agreed local `schedule.daily_at` in `HH:MM`
   and `schedule.timezone` as an IANA time zone. If the user has no preference,
   use `09:00` in `America/Los_Angeles`.
   [arXiv announcement schedule](https://info.arxiv.org/help/availability.html#announcement-schedule)
7. Follow [Seed research](seed-research.md) for every topic using the agreed draft
   descriptions and preferences. Put proposals in
   `user/<user_id>/seed-proposals/<topic_id>.md`, verify the references, and check for
   overlap across topics. Show the proposals to the user and discuss any
   borderline papers or resulting changes to topic boundaries.
8. Assemble the profile with the approved seed candidates and the template's
   `version`. Set `updated_at` to the current date and `updated_by` to `agent`.
   Show the full diff
   against `user/<user_id>/profile.yaml` or against an empty file for a new profile.
   Get confirmation, write the file, and run `paperflow check`. Verify that
   the provider checks and profile validation pass. Check that every active
   topic has at least five resolved seeds if Interest is on. For Explore-only
   profiles, review seed warnings for topics the user wants scored.
   If a seed fails to resolve, verify
   its identifier or exact title and show any proposed replacement in a new
   diff. Get confirmation before writing and rerun `paperflow check`.
9. Run `paperflow daily` manually, then open the page and summarize the run
   using [Cards](cards.md).
   Inspect the trained gate as described in [Seed research](seed-research.md).
   If the command fails, run `paperflow check`, address the failure, and use
   `paperflow status` for run and queue details. If there are no cards, check
   whether the run finished and whether candidates were available. On a new
   installation, journal and conference queues need on-demand ingest. If the
   user wants a trial of those queues, follow [Add a venue](add-venue.md).
10. After the first run and card review, run `paperflow schedule install` and
    then `paperflow schedule status`. Check that registration succeeded and
    report the configured time and time zone. If installation fails, run
    `paperflow check`, then inspect the scheduler error. On a Linux host where
    the job should run without an active login, check whether the user's
    systemd session has lingering enabled. If the schedule changes, confirm the
    profile diff, run `paperflow check`, and reinstall the schedule.
