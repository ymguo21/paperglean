## Summary

<!-- What does this change do, and why? Link the issue it addresses, e.g. "Fixes #123". -->

## Testing

<!-- How you checked the change: new or updated tests, commands you ran, a dry-run ingest, ... -->

## Checklist

- [ ] `uv run python -m pytest -q` and `uv run ruff check .` pass.
- [ ] New behaviour has offline tests; nothing in the default test run touches the network.
- [ ] `uv.lock` is updated if `pyproject.toml` changed; no new runtime dependency without discussion.
- [ ] README, `AGENTS.md` and affected playbooks are updated for user-facing changes.
- [ ] `CHANGELOG.md` has an entry under "Unreleased" for any user-visible change.
- [ ] No credentials, personal data or files from `user/` (other than the tracked templates) are included.
- [ ] Code the change does not otherwise touch is not reformatted or re-sorted.
