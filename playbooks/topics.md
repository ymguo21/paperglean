# Add, retire, or refine a topic

1. Read `user/<user_id>/profile.yaml` and identify the topic by stable `id` or
   display `name`. If the request could refer to more than one topic, ask the
   user which one they mean. If the profile is missing, use
   [Create a profile](create-profile.md).
2. Prepare the requested change.

   - **Add a topic.** Ask which problems, methods, and adjacent work belong.
     Draft a unique `id`, `name`, and `description`. Reuse the original ID if
     the user is reviving an inactive topic. Follow [Seed research](seed-research.md),
     compare against existing topics, and present the proposal in
     `user/<user_id>/seed-proposals/<topic_id>.md`. Use the agreed description and
     verified seeds in the profile diff, with `active: true`.
   - **Retire a topic.** Set `active: false` and keep the entry and its ID.
     Existing feedback and history remain available when the topic is revived.
   - **Refine a topic.** Ask for examples of papers that should enter or leave
     its scope. Edit `description` while keeping the ID. Check the existing
     seeds against the new description, and use the seed procedure to replace
     any outside the revised scope.
3. Show the diff for `user/<user_id>/profile.yaml` and get confirmation. Apply the
   approved change and run `paperflow check`. Confirm profile validation and
   seed resolution. If a seed or field fails, use the diagnostic to prepare
   a corrected diff, get confirmation again, and rerun the check.
4. Tell the user which change passed validation. The next `paperflow daily`
   trains the gate with the active topics and uses their descriptions for
   screening. Use `paperflow gate-status` to inspect the trained gate and
   `user/<user_id>/data/gate/<topic_id>.yaml` for the generated topic report.
