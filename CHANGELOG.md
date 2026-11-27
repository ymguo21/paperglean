# Changelog

All notable changes to PaperGlean are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Support for Python 3.13 and 3.14 alongside 3.12.
- Continuous integration on Linux and macOS for every supported Python version, running Ruff and
  the offline test suite.
- Contributor guide, security policy, issue and pull-request templates, and this changelog.
- Package metadata (project URLs, keywords and classifiers).

## [0.1.0]

First public version.

### Added

- Daily arXiv ingest into a local per-user SQLite paper pool, with on-request ingest of accepted
  papers from ICLR, ICML, NeurIPS and COLT (latest five editions) and from JMLR and Nature Machine
  Intelligence.
- Interest topics trained from seed papers and ratings, an Explore queue drawn from a weekly
  research map, and per-venue quotas for both.
- Screening from the outline, introduction and conclusion of the full text, with an LLM gist,
  Problem / Idea / Contribution breakdown and a 1–5 quality score.
- A local card page with Read, Interest, Quality, notes and Deep read marks, explanations of each
  recommendation, and extra rounds on demand.
- Deep-reading conversations with a coding agent and Markdown archives of them.
- Paper tools (`paperglean paper search|show|citations|references|similar|fetch`) over arXiv,
  OpenReview, Semantic Scholar and PubMed, exportable as a standalone MCP server.
- Venue and full-text fetcher plugins loaded from `user/shared/plugins/`.
- Multiple users per installation and daily scheduling with systemd or launchd.
