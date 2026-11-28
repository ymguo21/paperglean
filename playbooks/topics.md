# Add, retire, or refine a topic

1. Read `user/<user_id>/profile.yaml` and find the topic by stable `id` or `name`. Ask the user to disambiguate if multiple match. If the profile is missing, use [Create a profile](create-profile.md).
2. Prepare the change:
   - **Add:** ask which problems, methods, and adjacent work belong. Ask whether the topic inherits `quotas.interest` or needs its own `quota` mapping for all venues it should draw from. Draft a unique `id`, `name`, and `description` in English, even when the conversation is in another language (reuse the original `id` when reviving an inactive topic). Follow [Seed research](seed-research.md), check overlap with existing topics, save the proposal to `user/<user_id>/seed-proposals/<topic_id>.md`, and include the agreed description and verified seeds with `active: true` in the profile diff.
   - **Retire:** set `active: false` while keeping the entry and its `id` so past feedback and history persist if revived.
   - **Refine:** ask for examples that should enter or leave scope, edit `description` in English keeping `id`, check existing seeds against the new scope, and replace out-of-scope seeds via [Seed research](seed-research.md).
3. Show the diff for `user/<user_id>/profile.yaml`, get confirmation, write, and run `paperglean check` to confirm profile validation and seed resolution. On any failure, confirm a corrected diff from the diagnostics and rerun `paperglean check`.
4. Report which change passed validation. The next `paperglean daily` trains the gate on active topics and uses their descriptions for screening. Inspect the trained gate via `paperglean gate-status` and `user/<user_id>/data/gate/<topic_id>.yaml`.
