# Discover emerging interests

1. Run `paperglean discover --json`. If `map` is null, say the research map builds on the next daily run once the pool is large enough, and stop. The command also names unlabeled clusters it reports, using the screening model; labels fall back to keywords. Labels and keywords are always English: quote them as they are, and gloss them in the user's language in chat if that helps.
2. Summarize in chat, most liked first:
   - **Emerging interests** (`emerging`): clusters outside your topics with at least two cards rated Interest 4–5 and a posterior mean of 0.6 or more. Give the label (or keywords), likes and dislikes, `near_topics` (adjacent) or "outside your topics' areas" (far), and the rated cards by reference. `screened_topics` counts the topics screening gave the liked cards: when most are an active topic rather than `Other`, present the cluster as an uncovered part of that topic (refine it with seeds from here), not as a new topic.
   - **Topics that may need refining** (`topic_spread`): an active topic whose liked cards fall in two or more research areas with at least two cards each. Name each cluster and its liked cards.
   - **Weaker signals** (`other_liked`): single liked cards that screening placed outside your topics, grouped by cluster, excluding clusters that hold topic seeds. Mention these only briefly.
   If all lists are empty, say no emerging interests yet and suggest rating Explore cards on the page.
3. Ask which emerging interest, if any, should become a topic, and whether a spread topic should be refined or split. Do not change the profile without that answer.
4. For a new topic, follow **Add** in [Manage topics](topics.md):
   - Draft `name` and `description` in English from the label, keywords, and the liked cards' titles; confirm the scope with the user.
   - Start [Seed research](seed-research.md) from the liked cards' papers and `central_papers[].seed_ref`, which are papers nearest the cluster center. Verify every seed with `paperglean paper show <ref>` and keep only papers that fit the agreed description.
   - Once the topic's seeds sit in this cluster, the cluster counts as covered by Interest and leaves the Explore and Discovery lists.
5. For a spread topic, follow **Refine** in [Manage topics](topics.md), or **Add** for the split-off part, using that cluster's liked cards as the starting evidence.
6. Show the diff for `user/<user_id>/profile.yaml`, get confirmation, write, and run `paperglean check`.
