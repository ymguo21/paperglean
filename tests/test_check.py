from datetime import date
from pathlib import Path

import yaml

from paperglean import check
from paperglean.config import load_settings
from paperglean.models import Bucket, SourceRecord
from paperglean.paths import REPO_ROOT, user_paths
from paperglean.store.db import Database


def test_check_warns_when_a_configured_venue_has_only_seeds(monkeypatch, capsys):
    for key in ("LLM_API_KEY", "LLM_MODEL", "EMBED_API_KEY"):
        monkeypatch.setenv(key, "offline")
    settings = load_settings()
    for probe in ("_llm", "_embedding", "_openreview"):
        monkeypatch.setattr(check, probe, lambda *_: "Reachable")
    monkeypatch.setattr(check, "create_embedding_client", lambda _: object())
    monkeypatch.setattr(check, "prepare_seeds", lambda *_: {})
    monkeypatch.setattr(check, "schedule_action", lambda *_, **__: {"registered": False})
    paths = user_paths()
    fixture = Path(__file__).with_name("fixtures") / "profile_with_seeds.yaml"
    raw = yaml.safe_load(fixture.read_text())
    raw["quotas"] = {"explore": {"jmlr": 1, "natmi": 0}}
    raw["topics"][0]["interest"] = {"arxiv": 1, "published": {"count": 1, "venues": ["iclr"]}}
    # Neither a published count of 0 nor an inactive topic needs its venues imported.
    quiet = {"published": {"count": 0, "venues": ["colt"]}}
    raw["topics"].append({**raw["topics"][0], "id": "t_quiet", "interest": quiet})
    raw["topics"][1]["interest"] = {"published": {"count": 1, "venues": ["icml"]}}
    paths.profile.write_text(yaml.safe_dump(raw))
    conference = SourceRecord(
        title="ICLR seed", abstract="Abstract", authors=(), paper_date=date(2026, 11, 21),
        bucket=Bucket.CONFERENCE, venue="ICLR", source="openreview", source_id="seed",
        url="https://example.test/iclr",
    )

    with Database(":memory:") as db:
        db.upsert_paper(conference, seed_only=True)
        assert check.run_check(db, settings, paths, REPO_ROOT)
        warnings = [line for line in capsys.readouterr().out.splitlines() if line.startswith("WARN Venue")]
        assert warnings == [
            "WARN Venue iclr — No imported papers. Run `paperglean ingest iclr`.",
            "WARN Venue jmlr — No imported papers. Run `paperglean ingest jmlr`.",
        ]

        db.upsert_paper(conference)
        assert check.run_check(db, settings, paths, REPO_ROOT)
        warnings = [line for line in capsys.readouterr().out.splitlines() if line.startswith("WARN Venue")]
        assert warnings == ["WARN Venue jmlr — No imported papers. Run `paperglean ingest jmlr`."]
