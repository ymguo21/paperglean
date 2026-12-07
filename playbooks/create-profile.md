# Create a research profile

1. Read [`user/alice.example/profile.yaml`](../user/alice.example/profile.yaml) for fields and defaults, or `user/<user_id>/profile.yaml` if it exists. Keep the draft separate until the user confirms the diff. Ask which `paths` to enable—Interest (topic-ranked) and Explore (journal/conference papers beyond topic ranking)—keeping at least one on.
2. Ask which research topics to follow (Explore-only profiles may use `topics: []`). For each topic, ask what problems/methods belong, what adjacent work to exclude, and whether specific papers define the boundary. Draft a display `name`, a `description` with concrete inclusion boundaries, and a stable unique `id` (keep existing IDs). Write `name` and `description` in English whatever language you and the user are speaking; screening and the research map use them as research vocabulary. Use `active: true` and global gate defaults unless tuned.
3. Ask for hard exclusions (`negative_constraints`) and what makes a contribution strong or weak in their field. Use the example's `quality_preferences.prefer` and `avoid` as starters and keep what the user endorses. Write both in English too. Screening scores papers with the ML rubric by default; if much of the user's reading is AI for science (the scientific object and its evidence chain are central, judged against journal standards), offer to enable the bundled AI4Science profile, or another field's profile, as [Screening rubrics](../docs/rubrics.md) describes. That is a `screening.profiles` change in `user/<user_id>/settings.yaml`, not a profile field: show its diff separately.
4. Ask for card language, volume, and quality bar, offering these defaults:

   | Field | Default |
   |---|---|
   | `output_language` | `en` (English) or `zh` (Simplified Chinese): the language of card text and deep reads only; topics, constraints and cluster labels stay in English |
   | `quotas.interest` | `{arxiv: 3, iclr: 1, neurips: 1, jmlr: 1}` per topic |
   | `quotas.explore` | `{iclr: 2, neurips: 2, jmlr: 1}` |
   | `tau_q` | 3 out of 5 |

   Ask whether each topic should use the Interest defaults or its own `quota` mapping. A topic's mapping replaces the defaults in full. Unlisted venues have zero quota.
5. Recommend `arxiv_categories` from the agreed topics and explain each choice. For ML and learning theory, start with `cs.LG`, `cs.AI`, and `stat.ML` (cross-lists included). For single-cell topics, note that relevant cross-listed `q-bio` papers are already included, and suggest adding a `q-bio` category if the user wants papers outside those cross-lists.
6. Ask when the user wants cards and in what time zone. arXiv normally announces at 20:00 US Eastern, Sunday–Thursday ([arXiv announcement schedule](https://info.arxiv.org/help/availability.html#announcement-schedule)). Convert to the user's time zone with a buffer and set `schedule.daily_at` (`HH:MM`) and `schedule.timezone` (IANA). Default if no preference: `09:00` in `America/Los_Angeles`.
7. Run [Seed research](seed-research.md) for every topic using the draft descriptions and negative constraints (not the quality preferences, which steer screening, not topic boundaries). It finds each topic's facets, chooses 2–3 seeds per facet and previews the draft with `paperglean discover --draft`, which works before the profile exists. Write proposals to `user/<user_id>/seed-proposals/<topic_id>.md`, verify references, check cross-topic overlap, and review borderline papers, facets and boundary changes with the user.
8. Assemble the profile with each topic's approved `facets` and their seeds, the template's `version`, `updated_at` set to today, and `updated_by: agent`. Show the full diff against `user/<user_id>/profile.yaml` (or an empty file if new), get confirmation, write the file, and run `paperglean check`.
   - Confirm provider checks and profile validation pass.
   - If Interest is on, verify every active topic has >=5 resolved seeds; for Explore-only profiles, review seed warnings for any topics the user wants scored.
   - For any unresolved seed, verify its identifier or exact title, confirm a new diff for any replacement, write, and rerun `paperglean check`.
9. Run `paperglean daily`, open and summarize the cards via [Cards](cards.md), and inspect the trained gate per [Seed research](seed-research.md).
   - On failure: run `paperglean check`, fix the cause, and check `paperglean status` for run/queue details.
   - If no cards appear, check run completion and candidate availability. Use [Add a venue](add-venue.md) to import papers for journal and conference quotas.
10. After the first run and card review, run `paperglean schedule install`, then `paperglean check`. Verify that the Schedule line reports it registered and give the configured time and time zone.
    - On failure: run `paperglean check`, then inspect the scheduler error. On Linux hosts that must run without an active login, check whether systemd lingering is enabled.
    - Whenever the schedule changes: confirm the profile diff, run `paperglean check`, and reinstall the schedule.
