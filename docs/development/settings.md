# Settings sections

`settings.yaml` holds the system settings a user can tune. Defaults live in
`paperglean/resources/settings.yaml`; a user's `user/<user_id>/settings.yaml` overrides any of them
and is deep-merged over the defaults. Each top-level key is a *section*, declared by the part of
the code that uses it. `paperglean.config.load_settings` merges the two files and loads every
registered section in turn; it knows no section's keys.

## Where the sections live

| Section (`Settings` attribute) | Declared in | Value |
|---|---|---|
| `ingest`, `sources`, `decision_overrides`, `arxiv_window_days` (a reader's `feeds` are in `profile.yaml`; `feeds` in settings is retired) | `paperglean/sources/settings.py` | `IngestSettings`, plugin option mappings, ids |
| `embedding` | `paperglean/embed/settings.py` | `EmbeddingSettings` |
| `llm` | `paperglean/llm/settings.py` | `LLMSettings` |
| `gate` | `paperglean/gate_settings.py` | `GateSettings` (the Membership Models' weights) |
| `discovery` | `paperglean/discovery_settings.py` | `DiscoverySettings` |
| `try_factor`, `screening` | `paperglean/screen/settings.py` | `int` (Explore's try budget), `ScreeningSettings` |
| `fulltext` | `paperglean/fulltext_settings.py` | `FulltextSettings`: each route's fetcher names (`Settings.fetch_routes`) and `retry_days` |
| `search` (`search_sources`) | `paperglean/search_settings.py` | search source names |
| `web` (`web_port`) | `paperglean/web_settings.py` | `int` |
| `deep_read` | `paperglean/deep_read_settings.py` | `DeepReadSettings` |
| `quality` | `paperglean/quality/settings.py` | `QualitySettings` |
| `select` | `paperglean/select_settings.py` | `SelectSettings` ([the pick loop](pipeline.md#the-pick-loop)) |
| `interest` | `paperglean/interest_settings.py` | `InterestSettings` ([attributes.md](attributes.md#interest)) |

`Settings` also carries `pdf` (PDF download limits, fixed in `paperglean/papers/config.py`), `env`
(credentials from `user/shared/.env`) and `warnings` (keys that were ignored).

The machinery is in `paperglean/settings/`: `registry.py` defines `Section` and `register`, and
`validate.py` holds the shared validators (`mapping`, `text`, `strings`, `integer`, `number`,
`boolean`, `iso_date`, `known_keys`, `read_yaml`, `merge`) and `ConfigError`. Import them from
`paperglean.settings`. `paperglean/profile.py` validates `profile.yaml` with the same validators;
the profile is a separate file and is not made of sections.

## Nested Interest tiers

| Setting | Default | Effect |
|---|---|---|
| `select.tier_reach.high` | `0.1` | Fraction at the top of the Slot in the high window, rounded up |
| `select.tier_reach.medium` | `0.3` | Cumulative fraction at the top in the medium window, rounded up. Requires `0 < high < medium < 1` |
| `select.tier_draws.high` | `0.5` | Probability of drawing the high window |
| `select.tier_draws.medium` | `0.2` | Probability of drawing the medium window |
| `select.tier_draws.low` | `0.3` | Probability of drawing the full Slot. All three probabilities must be nonnegative and sum to 1 |
| `select.tier_step` | `5` | Minimum size of high and minimum number of additional papers in medium, capped by the Slot size. Accepts nonnegative integers |

Existing `select.tier_sizes`, `select.tier_shares` and `select.min_tier_size` are retired. The
warnings point to `select.tier_reach`, `select.tier_draws` and `select.tier_step` respectively.
`discovery.tier_sizes` and `discovery.tier_shares` also point to the new keys. The old band sizes
are ignored. Medium reach now includes high.

## How a section is declared

```python
# paperglean/discovery_settings.py (shortened)
@dataclass(frozen=True, kw_only=True)
class DiscoverySettings:
    papers_per_cluster: int
    rebuild_days: int


def _load(raw: dict) -> DiscoverySettings:
    return DiscoverySettings(
        papers_per_cluster=integer(raw.get("papers_per_cluster"), "discovery.papers_per_cluster", 10),
        rebuild_days=integer(raw.get("rebuild_days"), "discovery.rebuild_days", 1),
    )


register(Section(
    "discovery", _load, keys=("papers_per_cluster", "rebuild_days"),
    retired_keys={"adjacent_share": "select.tier_draws", "core_share": "select.tier_draws"},
))
```

`Section` takes the YAML key and a loader, which receives the merged value and returns the typed
value the code reads (a frozen dataclass for a mapping). The other fields are documented on
`Section`:

- `attribute`: the `Settings` attribute, when it differs from the key (`search` fills `search_sources`).
- `keys`: the keys a mapping accepts, dotted for nested mappings (`reasoning.effort`). A mapping
  keyed by ids, such as `embedding.options` or `sources`, is listed by its own name or not at all
  and validated by the loader.
- `unknown`: what happens to a key outside `keys` (below), and `hint`, text appended to that message.
- `optional`: keys in `keys` that have no default in the bundled file.
- `retired_keys`: top-level keys of the section that no longer have an effect, each mapped to the setting
  that replaced it (below).
- `missing`: the value the loader receives when the key is absent from both files.
- `env` and `finish`: the `.env` variables the section reads, and a step that receives the loaded
  value and those credentials (an empty mapping when credentials are not loaded), such as applying
  `EMBED_MODEL` or `LLM_MODEL`.

Names in error messages are the names users write (`discovery.rebuild_days`). Agents and
playbooks quote these messages, so keep existing ones unchanged.

Sections check venue ids, embedding providers, LLM backends, rubrics and fetchers against their
registries when settings load, so commands load plugins first (`registry.load_plugins()` in
`paperglean/cli.py` and `paperglean/web.py`).

## Add a setting to an existing section

1. Add the default, with a short comment, to `paperglean/resources/settings.yaml`. If the setting
   has no default, list it in the section's `optional` instead.
2. Add the key to the section's `keys`, a field to its dataclass, and validate it in the loader
   with the helpers from `paperglean.settings`.
3. Read it as an attribute, such as `settings.discovery.rebuild_days`.
4. Describe it in `playbooks/settings.md` and add a test with the message for an invalid value.

`tests/test_settings_sections.py` fails if the bundled file has a key that no section accepts, or a
section accepts a key without a default that is not listed in `optional`.

## Add a section

1. Declare the dataclass, loader and `register(Section(...))` in a module of the area that uses it.
   Import only `paperglean.settings` and light modules at the top; import registries or heavy
   modules inside the loader. Do not reach into another section's value: a section validates only
   its own key.
2. **Add the module to `SECTION_MODULES` in `paperglean/config.py`.** This is the one manual step.
   Sections load in that order (each module's sections in registration order), and the modules are
   imported only when settings load, because several area packages import `paperglean.config`.
3. Add a typed field for the section's attribute to `Settings` in `paperglean/config.py` (the
   import for its type goes under `TYPE_CHECKING`). A test checks that the fields and the
   registered sections match.
4. Add its defaults to `paperglean/resources/settings.yaml`, and follow steps 3–4 above.

Code under `paperglean/papers/` is exported as the standalone paper-server and must not import
`paperglean.settings`; declare a section for it outside that package, as `fulltext_settings.py`
does for the fetch order.

## Unknown keys

A section with `unknown="reject"` raises `<name> contains unknown parameters: <keys>`, listing the
keys in sorted order. A section with `unknown="warn"` loads without the key and adds a line to
`Settings.warnings`, which `paperglean check` prints as `WARN Settings — <file>: <key> is not a
setting and is ignored (known keys in <name>: ...)`. Unknown top-level keys are always warnings.

`llm` and `web` warn, because they ignored unknown keys before sections existed and user files
with such keys must keep loading; every other mapping section rejects. Choose `reject` for a new
section. A removed top-level key whose users must act is retired with `retire(key, message)`,
which fails to load a user file that still has it (`journals` is the one retired key).

A key inside a section that no longer has an effect, but whose old value does no harm, goes in the
section's `retired_keys` with its replacement. A user file that still sets it loads, even in a
section that rejects unknown keys, and `paperglean check` prints `WARN Settings — <file>: <name>.<key>
no longer has an effect and is ignored; use <replacement> instead`. `discovery.adjacent_share` and
`discovery.core_share` are retired this way. `select.tier_draws` is the shared replacement.

## Credentials

`.env` values are part of `Settings.env`. The variables read are those the sections list in `env`,
the paper tools' keys (`ENV_KEYS` in `paperglean/papers/config.py`) and every variable a loaded
plugin declares; a variable in the process environment wins over the file. The variable names and
fixed provider behaviour live with their areas: `API_KEY_ENV`, `MODEL_ENV` and `BASE_URL_ENV` in
`paperglean/embed/settings.py` and `paperglean/llm/settings.py`, and `STORE` and
`INVALID_OUTPUT_RETRIES` in the latter.
