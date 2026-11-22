# Explain or tune settings and hyperparameters

1. Read `user/profile.yaml` (if present), `paperflow/resources/settings.yaml`,
   and `user/settings.yaml` (if present) so you can report the user's actual
   effective values rather than generic defaults.
2. Explain the knobs in plain, everyday language—focus on what changing each
   setting *feels like* in the daily reading feed, not raw implementation
   jargon:
   - **Reading paths (`paths` in `user/profile.yaml`)**. Interest brings in
     papers ranked by your topics. Explore brings in recent journal papers
     and selected conference papers. Both default to on, and at least one
     must stay on. Explore cards still show interest scores when PaperFlow
     can train on your topics. A path keeps its quotas while it is off, and
     PaperFlow uses them again when you turn it on.
   - **Daily volume (`quotas` in `user/profile.yaml`)**: How many cards per day
     come from each source (`interest.arxiv`, `interest.journal`,
     `interest.conference`, `explore.journal`, `explore.conference`), and how
     many cards each extra round (`paperflow daily --extra`) adds.
   - **Quality bar (`tau_q` in `user/profile.yaml`, 1–5)**: The minimum score a
     paper must earn to become a card. Higher means fewer, stricter picks;
     lower means wider coverage.
   - **Sources & schedule (`arxiv_categories`, `schedule` in
     `user/profile.yaml`)**: Which arXiv areas are pulled daily and when the
     daily batch runs.
   - **Taste rules (`quality_preferences` in `user/profile.yaml`)**: Plain-text
     `prefer` and `avoid` criteria that steer the LLM screener.
   - **Screening budget & recency (`try_factor`, `arxiv_window_days` in
     `user/settings.yaml`)**: How hard PaperFlow tries to fill each card slot
     before stopping (to control LLM cost), and how many recent days of arXiv
     papers stay eligible.
   - **Interest classifier weights (`gate`: `C`, `w_seed`, `w_pos`, `w_neg`,
     `n_background` in `user/settings.yaml`)**: How strongly your 1–5 interest
     ratings pull the topic ranking compared with your initial seed papers.
3. If the user asks to change a setting:
   - Put personal choices (`paths`, `quotas`, `tau_q`, `arxiv_categories`, `schedule`,
     `quality_preferences`) in `user/profile.yaml`.
   - Put system overrides (`try_factor`, `arxiv_window_days`, `gate`, `web`,
     `decision_overrides`) in `user/settings.yaml` (creating it if needed).
   - Never edit `paperflow/resources/settings.yaml` for personal preferences,
     and never edit `user/.env`.
   - Show the proposed diff and get confirmation before writing
     `user/profile.yaml` or `user/settings.yaml`.
4. After applying an approved edit, run `paperflow check` to confirm the
   configuration validates cleanly. If `schedule` changed, reinstall the
   schedule with `paperflow schedule install` when appropriate.
