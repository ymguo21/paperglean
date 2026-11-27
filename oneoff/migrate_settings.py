"""One-off: upgrade user settings.yaml files from the `journals:` block to `ingest:` and `sources:`.

Run from the repository root after updating to the venue registry:

    uv run python oneoff/migrate_settings.py             # print the diff for each user
    uv run python oneoff/migrate_settings.py --apply     # write it, keeping settings.yaml.bak

Add `--user <user_id>` to limit the run to one user. Without it, every user under the data
root (`PAPERGLEAN_HOME`, default `user/`) is processed. Files without a `journals:` block are
left alone. The rewrite maps:

    journals.backfill_years      -> ingest.journal_backfill_years
    journals.natmi.article_types -> sources.natmi.article_types
    journals.natmi.issn          -> dropped (the ISSN is now part of the built-in venue)
    journals.jmlr                -> dropped (JMLR takes no options)
    journals.<other>             -> sources.<other>

A rewritten file loses its YAML comments; the diff shows the result before you apply it.
"""

import argparse
import difflib
import shutil
import sys

import yaml

from paperglean.paths import UserPaths, paperglean_home, user_ids, validate_user_id

NATMI_ISSN = "2522-5839"


def migrate(raw: dict) -> tuple[dict, list[str]]:
    """Return the upgraded settings and notes about anything dropped or kept as is."""
    notes: list[str] = []
    journals = raw.get("journals")
    if not isinstance(journals, dict):
        raise ValueError("`journals` is not a mapping; fix it by hand")
    ingest = dict(raw.get("ingest") or {})
    sources = {key: dict(value or {}) for key, value in (raw.get("sources") or {}).items()}
    for key, value in journals.items():
        if key == "backfill_years":
            if "journal_backfill_years" in ingest and ingest["journal_backfill_years"] != value:
                notes.append(f"kept ingest.journal_backfill_years={ingest['journal_backfill_years']}; "
                             f"dropped journals.backfill_years={value}")
            else:
                ingest["journal_backfill_years"] = value
            continue
        options = dict(value or {})
        if key == "natmi" and "issn" in options:
            issn = options.pop("issn")
            if str(issn) != NATMI_ISSN:
                notes.append(f"dropped journals.natmi.issn={issn!r}; the built-in ISSN {NATMI_ISSN} is used")
        if key == "jmlr" and options:
            notes.append(f"dropped journals.jmlr options {sorted(options)}; JMLR takes none")
            options = {}
        merged = sources.get(key, {})
        for option, setting in options.items():
            if option in merged and merged[option] != setting:
                notes.append(f"kept sources.{key}.{option}; dropped journals.{key}.{option}")
            else:
                merged[option] = setting
        if merged:
            sources[key] = merged
    upgraded = {}
    for key, value in raw.items():
        if key == "journals":
            if ingest:
                upgraded["ingest"] = ingest
            if sources:
                upgraded["sources"] = sources
        elif key not in {"ingest", "sources"}:
            upgraded[key] = value
    return upgraded, notes


def _dump(raw: dict) -> str:
    return yaml.safe_dump(raw, sort_keys=False, allow_unicode=True, default_flow_style=False) if raw else ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--user", help="Only process this user ID")
    parser.add_argument("--apply", action="store_true", help="Write the changes (default: report only)")
    args = parser.parse_args()

    home = paperglean_home()
    if args.user:
        validate_user_id(args.user)
        selected = [args.user]
    else:
        selected = user_ids(home)
    if not selected:
        print(f"No users found under {home}")
        return 1

    failed = False
    for user in selected:
        path = UserPaths(home, user).user_settings
        if not path.is_file():
            print(f"{user}: no settings.yaml, nothing to do")
            continue
        text = path.read_text(encoding="utf-8")
        raw = yaml.safe_load(text) or {}
        if not isinstance(raw, dict) or "journals" not in raw:
            print(f"{user}: already up to date")
            continue
        try:
            upgraded, notes = migrate(raw)
        except ValueError as exc:
            print(f"{user}: {exc}", file=sys.stderr)
            failed = True
            continue
        new_text = _dump(upgraded)
        print(f"{user}: {path}")
        sys.stdout.writelines(difflib.unified_diff(
            text.splitlines(keepends=True), new_text.splitlines(keepends=True),
            fromfile="settings.yaml (current)", tofile="settings.yaml (upgraded)",
        ))
        for note in notes:
            print(f"  note: {note}")
        if args.apply:
            backup = path.with_name("settings.yaml.bak")
            shutil.copy2(path, backup)
            path.write_text(new_text, encoding="utf-8")
            print(f"  written; previous file saved as {backup.name}")
    if not args.apply:
        print("Report only. Re-run with --apply to write the changes.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
