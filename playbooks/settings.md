# Explain or tune settings and hyperparameters

1. Read `user/<user_id>/profile.yaml` (if present), `paperglean/resources/settings.yaml`, and `user/<user_id>/settings.yaml` (if present) to report the user's effective values rather than generic defaults.
2. Explain settings in plain language—how each change *feels* in the daily feed, not implementation jargon:
   - **Reading paths** (`paths` in `profile.yaml`): Interest ranks by your topics; Explore adds recent journal and selected conference papers. Both default on; >=1 must stay on. Explore cards still show interest scores when topics can train. Turning a path off preserves its quotas for when you re-enable it.
   - **Daily volume** (`quotas` in `profile.yaml`): daily cards per source (`interest.arxiv`, `interest.journal`, `interest.conference`, `explore.journal`, `explore.conference`) and cards added per `paperglean daily --extra`.
   - **Quality bar** (`tau_q` in `profile.yaml`, 1–5): minimum score to become a card (higher = fewer, stricter; lower = wider coverage).
   - **Sources & schedule** (`arxiv_categories`, `schedule` in `profile.yaml`): daily arXiv categories and run time.
   - **Taste rules** (`quality_preferences` in `profile.yaml`): plain-text `prefer` / `avoid` criteria steering the LLM screener.
   - **Screening budget & recency** (`try_factor`, `arxiv_window_days` in `user/<user_id>/settings.yaml`): how hard PaperGlean tries to fill each slot before stopping (LLM cost control), and how many recent days of arXiv papers stay eligible.
   - **Interest classifier weights** (`gate`: `C`, `w_seed`, `w_pos`, `w_neg`, `n_background` in `user/<user_id>/settings.yaml`): how strongly 1–5 interest ratings pull topic rankings relative to initial seeds. A topic's own `gate` block in `profile.yaml` overrides any of these for that topic only.
3. Applying changes:
   - Personal choices (`paths`, `quotas`, `tau_q`, `arxiv_categories`, `schedule`, `quality_preferences`, per-topic `gate`) go in `user/<user_id>/profile.yaml`.
   - System overrides (`try_factor`, `arxiv_window_days`, `gate`, `web`, `decision_overrides`, `web.port`) go in `user/<user_id>/settings.yaml` (create if needed; check used ports with `paperglean user list`).
   - Never edit `paperglean/resources/settings.yaml` for personal preferences, and never edit `user/shared/.env`.
   - Show the proposed diff and get confirmation before writing `user/<user_id>/profile.yaml` or `user/<user_id>/settings.yaml`.
4. After applying an approved edit, run `paperglean check`. If `schedule` changed, run `paperglean schedule install` when appropriate.
