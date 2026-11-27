# Explain or tune settings and hyperparameters

1. Read `user/<user_id>/profile.yaml` (if present), `paperglean/resources/settings.yaml`, and `user/<user_id>/settings.yaml` (if present) to report the user's effective values rather than generic defaults.
2. Explain settings in plain language—how each change *feels* in the daily feed, not implementation jargon:
   - **Reading paths** (`paths` in `profile.yaml`): Interest ranks by your topics; Explore adds recent journal papers and oral or spotlight conference papers from the venues you list. Both default on; >=1 must stay on. Explore cards still show interest scores when topics can train. Turning a path off preserves its quotas for when you re-enable it.
   - **Daily volume** (`quotas` in `profile.yaml`): the maximum cards per venue.
     - `quotas.interest` applies to each active topic. A topic's own `quota` replaces it entirely: venues it does not list get zero, and `quota: {}` gives that topic no Interest cards.
     - `quotas.explore` applies per conference or journal; unlisted venues get no Explore cards.
     - A day's maximum is the sum of every active topic's quotas plus the Explore quotas; each `paperglean daily --extra` adds one more round of the same size. Fewer cards appear when papers miss the quality bar or a venue runs out.
     - Interest picks each topic's top-ranked papers in a venue even when none is closely related, so list only venues relevant to that topic in its `quota`.
   - **Quality bar** (`tau_q` in `profile.yaml`, 1–5): minimum score to become a card (higher = fewer, stricter; lower = wider coverage).
   - **Sources & schedule** (`arxiv_categories`, `schedule` in `profile.yaml`): daily arXiv categories and run time.
   - **Taste rules** (`quality_preferences` in `profile.yaml`): plain-text `prefer` / `avoid` criteria steering the LLM screener.
   - **Screening budget & recency** (`try_factor`, `arxiv_window_days` in `user/<user_id>/settings.yaml`): how hard PaperGlean tries to fill each slot before stopping (LLM cost control), and how many recent days of arXiv papers stay eligible.
   - **Explore discovery** (`discovery`: `papers_per_cluster`, `rebuild_days`, `adjacent_share` in `user/<user_id>/settings.yaml`): Explore groups the pool into clusters of about `papers_per_cluster` papers, rebuilt every `rebuild_days` (or when the pool grows by 20%). Clusters holding topic seeds stay with Interest; each Explore card comes from a different cluster, `adjacent_share` of them from clusters in the same area as your topics and the rest from farther areas. Clusters whose cards you rate 4–5 come up more often, and 1–2 less. `paperglean gate-status` reports Explore hit rates under `discovery` to judge a change.
   - **Interest classifier weights** (`gate`: `C`, `w_seed`, `w_pos`, `w_neg`, `n_background` in `user/<user_id>/settings.yaml`): how strongly 1–5 interest ratings pull topic rankings relative to initial seeds. A topic's own `gate` block in `profile.yaml` overrides any of these for that topic only.
3. Applying changes:
   - Personal choices (`paths`, `quotas`, `tau_q`, `arxiv_categories`, `schedule`, `quality_preferences`, per-topic `quota` and `gate`) go in `user/<user_id>/profile.yaml`.
   - System overrides (`try_factor`, `arxiv_window_days`, `gate`, `discovery`, `web`, `decision_overrides`, `web.port`) go in `user/<user_id>/settings.yaml` (create if needed; check used ports with `paperglean user list`).
   - Never edit `paperglean/resources/settings.yaml` for personal preferences, and never edit `user/shared/.env`.
   - Show the proposed diff and get confirmation before writing `user/<user_id>/profile.yaml` or `user/<user_id>/settings.yaml`.
4. After applying an approved edit, run `paperglean check`. If `schedule` changed, run `paperglean schedule install` when appropriate.
