"""The plugin API in `paperglean.plugin` changes only on purpose.

The snapshot below freezes what plugins may rely on: the exported names, the decorator and
factory parameters, and the public fields, properties and methods of the classes plugins handle.
Fields are listed in order (positional construction depends on it); a trailing `=` marks a
field or parameter with a default.
"""

import dataclasses
import inspect

from paperglean import plugin

API_VERSION = 2
NAMES = [
    "API_VERSION", "Bucket", "DecisionType", "Document", "ExtractionError", "FetchContext", "IngestContext", "Record",
    "SourceRecord", "TransientPDFError", "VenueSpec", "conference", "crossref_journal", "fetcher", "journal",
    "openreview_venue", "pmlr_venue", "pubmed_journal", "register",
    "EmbeddingClient", "EmbeddingContext", "EmbeddingError", "EmbeddingRateLimitError", "HttpEmbeddingClient",
    "embedding_provider", "normalize_vectors",
    "SearchContext", "SourceError", "search_source",
    "feed",
    "LLMContext", "LLMError", "LLMOutputError", "LLMRequest", "LLMResult", "Usage", "llm_backend",
    "ContributionProfile", "ContributionType", "Rubric", "register_profile", "register_rubric",
]
FUNCTIONS = {
    "embedding_provider": ["name", "*options=None", "*needs_api_key=True", "*vector_options=()", "*env=()"],
    "normalize_vectors": ["values", "count", "dimensions"],
    "llm_backend": ["name", "*options=None", "*needs_api_key=True", "*env=()"],
    "register_profile": ["profile"],
    "register_rubric": ["rubric"],
    "conference": ["id", "*name", "*route", "*hosts=None", "*options=None", "*editions=None",
                   "*default_decision=<DecisionType.UNTIERED: 'untiered'>", "*env=()"],
    "journal": ["id", "*name", "*route", "*hosts=None", "*options=None", "*env=()"],
    "feed": ["id", "*name", "*route", "*hosts=None", "*options=None", "*env=()"],
    "fetcher": ["name", "*hosts=None", "*env=()", "*description=''", "*version=None"],
    "register": ["spec"],
    "search_source": ["name", "*description=''", "*hosts=None", "*env=()"],
    "crossref_journal": ["id", "name", "issn", "*route", "*types=('journal-article',)", "*origin='builtin'"],
    "openreview_venue": ["id", "name", "*venue_id='{name}.cc/{year}/Conference'", "*rating_field=None",
                         "*route='ml'", "*origin='builtin'"],
    "pmlr_venue": ["id", "name", "match", "*decision=<DecisionType.UNTIERED: 'untiered'>", "*route='ml'",
                   "*origin='builtin'"],
    "pubmed_journal": ["id", "name", "abbreviation", "*pdf_url=None", "*query=None", "*route='ai4bio'",
                       "*origin='builtin'"],
}
CLASSES = {
    "Record": {
        "fields": ["title", "abstract", "url", "paper_date", "authors=", "pdf_url=", "doi=", "arxiv_id=",
                   "openreview_id=", "source_id=", "decision_raw=", "decision_type=", "rating_mean=",
                   "article_type=", "venue_year=", "raw=", "pmid=", "pmcid=", "preprint_doi="],
        "members": {"to_source_record": ["spec", "ctx", "*default_decision=None"]},
    },
    "VenueSpec": {
        "fields": ["id", "name", "bucket", "fetch", "editions=", "hosts=", "options=", "origin=", "env=", "route="],
        "members": {"kind": "property", "validate_options": ["raw"]},
    },
    "IngestContext": {
        "fields": ["venue", "today", "year=", "since=", "limit=", "options=", "env=", "decision_overrides=",
                   "editions=", "stats="],
        "members": {"client": "property", "count": ["name", "amount=1"], "close": []},
    },
    "FetchContext": {
        "fields": ["client", "record", "settings", "route=", "figures="],
        "members": {"env": "property", "resolved_arxiv_id": "property", "arxiv_id": [],
                    "download": ["url", "missing", "*headers=None"]},
    },
    "SearchContext": {
        "fields": ["source", "keywords", "since=", "env=", "max_results="],
        "members": {"client": "property", "record": ["*title", "*url", "fields"], "close": []},
    },
    "Document": {"fields": ["source", "markdown", "pdf=", "pages=", "version=", "jats="], "members": {}},
    "EmbeddingContext": {
        "fields": ["provider", "model", "dimensions", "api_key=", "base_url=", "options=", "env="],
        "members": {},
    },
    "LLMContext": {"fields": ["backend", "model", "api_key=", "base_url=", "options=", "env="], "members": {}},
    "LLMRequest": {"fields": ["name", "instructions", "input", "schema", "effort", "max_output_tokens="], "members": {}},
    "LLMResult": {"fields": ["output", "usage="], "members": {}},
    "Usage": {"fields": ["input_tokens=", "cached_tokens=", "output_tokens="], "members": {}},
    "ContributionProfile": {
        "fields": ["id", "choice", "calibration", "types", "soundness=", "rubric=", "origin=", "card="],
        "members": {"type_names": []},
    },
    "ContributionType": {"fields": ["name", "definition", "guidance="], "members": {}},
    "Rubric": {"fields": ["name", "template", "schema", "profiles", "validate=", "origin="], "members": {}},
    "SourceRecord": {
        "fields": ["title", "abstract", "authors", "paper_date", "bucket", "url", "pdf_url=", "arxiv_id=", "doi=",
                   "openreview_id=", "pmid=", "pmcid=", "preprint_doi=", "venue=", "venue_year=", "decision_raw=",
                   "decision_type=", "rating_mean=", "source", "source_id", "s2_id=", "openalex_id=", "citation_count=", "article_type=", "raw="],
        "members": {},
    },
}

HOW_TO_CHANGE = """
How to proceed:
- An accidental change: restore the old name, parameter or field.
- An additive change (a new export, a new keyword-only parameter with a default, a new field with
  a default after the existing ones): keep API_VERSION and add it to the snapshot in
  tests/test_plugin_api.py.
- A breaking change: bump API_VERSION in paperglean/plugin.py and in this test, update the snapshot,
  and describe the break and the migration in CHANGELOG.md and docs/plugins.md."""


def _parameters(func, *, method: bool = False) -> list[str]:
    result = []
    for index, parameter in enumerate(inspect.signature(func).parameters.values()):
        if method and index == 0:
            continue
        prefix = "*" if parameter.kind == parameter.KEYWORD_ONLY else ""
        default = "" if parameter.default is parameter.empty else f"={parameter.default!r}"
        result.append(f"{prefix}{parameter.name}{default}")
    return result


def _fields(cls) -> list[str]:
    return [
        f"{field.name}=" if field.default is not dataclasses.MISSING or field.default_factory is not dataclasses.MISSING
        else field.name
        for field in dataclasses.fields(cls) if not field.name.startswith("_")
    ]


def _members(cls) -> dict:
    fields = {field.name for field in dataclasses.fields(cls)}
    members = {}
    for name, value in vars(cls).items():
        if name.startswith("_") or name in fields:
            continue
        if isinstance(value, property):
            members[name] = "property"
        elif callable(value):
            members[name] = _parameters(value, method=True)
    return members


def _additive(old: list[str], new: list[str], *, keyword_only: bool) -> bool:
    """Whether `new` keeps `old` in place and only appends entries with defaults."""
    extra = new[len(old):]
    return new[:len(old)] == old and all("=" in item and (item.startswith("*") or not keyword_only) for item in extra)


def _compare(where: str, old: list[str], new: list[str], breaking: list, additive: list, *, keyword_only: bool):
    if old == new:
        return
    if _additive(old, new, keyword_only=keyword_only):
        additive.append(f"{where}: added {new[len(old):]}")
    else:
        breaking.append(f"{where}: was {old}, now {new}")


def test_plugin_api_matches_the_snapshot():
    breaking, additive = [], []
    if plugin.API_VERSION != API_VERSION:
        breaking.append(f"API_VERSION is {plugin.API_VERSION}; the snapshot describes version {API_VERSION}")
    names = sorted(plugin.__all__)
    breaking += [f"export {name} was removed" for name in NAMES if name not in names]
    additive += [f"export {name} was added" for name in names if name not in NAMES]
    for name in NAMES:
        assert hasattr(plugin, name), f"paperglean.plugin lists {name} but does not define it"
    for name, old in FUNCTIONS.items():
        if hasattr(plugin, name):
            _compare(f"{name}()", old, _parameters(getattr(plugin, name)), breaking, additive, keyword_only=True)
    for name, expected in CLASSES.items():
        cls = getattr(plugin, name, None)
        if cls is None:
            continue
        _compare(f"{name} fields", expected["fields"], _fields(cls), breaking, additive, keyword_only=False)
        members = _members(cls)
        for member, old in expected["members"].items():
            if member not in members:
                breaking.append(f"{name}.{member} was removed")
            elif old == "property" or members[member] == "property":
                if old != members[member]:
                    breaking.append(f"{name}.{member} was {old}, now {members[member]}")
            else:
                _compare(f"{name}.{member}()", old, members[member], breaking, additive, keyword_only=True)
        additive += [f"{name}.{member} was added" for member in members if member not in expected["members"]]
    message = ""
    if breaking:
        message += "Breaking changes to the plugin API:\n  " + "\n  ".join(breaking) + "\n"
    if additive:
        message += "Additions to the plugin API that the snapshot does not list yet:\n  " + "\n  ".join(additive) + "\n"
    assert not message, message + HOW_TO_CHANGE


def test_compatibility_promise_is_documented():
    assert isinstance(plugin.API_VERSION, int)
    assert "API_VERSION" in plugin.__doc__ and "additive" in plugin.__doc__


def test_the_comparison_tells_additive_from_breaking_changes():
    breaking, additive = [], []
    _compare("f()", ["id", "*name"], ["id", "*name", "*env=()"], breaking, additive, keyword_only=True)
    _compare("g()", ["id", "*name"], ["id", "*title"], breaking, additive, keyword_only=True)
    _compare("h()", ["id", "*name"], ["id", "*name", "*extra"], breaking, additive, keyword_only=True)
    _compare("C fields", ["a", "b="], ["a", "b=", "c="], breaking, additive, keyword_only=False)
    _compare("D fields", ["a", "b="], ["a", "c=", "b="], breaking, additive, keyword_only=False)
    assert additive == ["f(): added ['*env=()']", "C fields: added ['c=']"]
    assert [item.split(":")[0] for item in breaking] == ["g()", "h()", "D fields"]
