# Discover emerging interests

1. Run `paperglean discover`. If `map` is null, say the research map builds on the next daily run once the pool is large enough, and stop.
   - The command makes at most one LLM call to draft themes, and only when the cards outside your topics or the active topics changed since the last draft; it also names unlabeled clusters in `topic_spread`. `drafts.source` says where the themes came from: `llm` (drafted now), `cache` (the earlier draft still applies), `embedding` (no draft: the LLM was unavailable or `--no-llm` was given and the draft is out of date, so the groups are unnamed), or null (fewer than two candidate cards).
   - Theme names, descriptions, and cluster labels are English research vocabulary: quote them as they are and explain them in the user's language in chat. `reason` is already in the profile's `output_language`.
2. Summarize in chat, largest theme first:
   - **Proposed topics** (`emerging`): themes the LLM found among the cards you rated Interest 4–5, or marked for deep reading without rating, that screening placed outside your active topics. For each give `name`, `description`, the member cards by `ref`, and the `relation`:
     - `new`: a topic of its own;
     - `part_of_topic`: an uncovered part of `related_topic`, so refine that topic rather than add one;
     - `broaden_topic`: next to `related_topic`, which could be broadened to cover it.
     Then say what the topic would bring (`preview`): about `pool_matches` papers in the pool and `recent_feed_matches` new feed papers in the last `window_days` days would score 0.5 or more on a gate trained on the member cards. When `preview.rough` is true (two or three cards) say the figures are rough. Mention `cohesion.percentile` when it is below 90 (the members are loosely related) and `near_topics`, active topics whose gate already gives these cards a probability of 0.2 or more: the theme overlaps them, which favours refining over adding.
     An entry with `name` null is an unnamed embedding group: list its cards. When `drafts.failed` is 1 the LLM call failed; run `paperglean check`, and once it passes, run `paperglean discover` again to name the groups.
   - **Topics that may need refining** (`topic_spread`): an active topic whose liked cards fall in two or more research areas with at least two cards each. Name each cluster and its liked cards.
   - **Topic health** (`topic_health`): active topics whose gate report flags `attention` (`seeds_poorly_recovered`, `screening_often_disagrees`), with `seed_median_rank` and `mismatch_rate`. Explain the flag and the remedy as **Inspect the trained gate** in [Manage topics](topics.md) describes.
   - **Other engaged cards** (`other_liked`): candidate cards in no theme. Mention them briefly; they join a theme once a related card appears.
   If every list is empty, say there are no emerging interests yet and suggest rating Explore cards, or marking them for deep reading, on the page.
3. Ask which proposal, if any, to act on: add a topic, refine or broaden an existing one, or split a spread topic. Do not change the profile without that answer.
4. For a new topic, follow **Add** in [Manage topics](topics.md):
   - Start from the theme's `name` and `description` (English); confirm the scope with the user and draft a unique `id`.
   - Start [Seed research](seed-research.md) from the member cards' papers and `preview.seed_candidates[].seed_ref`, the unscreened pool papers the theme's preview gate scores highest, as candidates for the topic's facets. Verify every seed with `paperglean paper show <ref>`, keep only papers that fit the agreed description, and preview the drafted facets with `paperglean discover --draft <file>`.
5. For `part_of_topic` or `broaden_topic`, follow **Refine** in [Manage topics](topics.md) for `related_topic_id`: extend its `description` to cover the theme and add seeds from the member cards and `seed_candidates`. For a spread topic, refine it, or **Add** the split-off part, using that cluster's liked cards as the starting evidence.
6. Show the diff for `user/<user_id>/profile.yaml`, get confirmation, write, and run `paperglean check`. Once a topic covers the theme, screening places its cards under that topic, so they leave this list.
