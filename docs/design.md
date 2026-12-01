# Skill Routers: design (alpha)

A Skill Router decides, for each user message, whether the agent should load one skill, and which. The answer is
one skill or silence, and silence is the default. Inside, it is retrieve-and-rerank with abstention.

This repository couples the router to an agent harness. The first harness is Hermes Agent, as a plugin. The first
mode is **Shadow**: it records what the router would have offered and never changes the agent's turn.

## Router (decision)

| Level | What | Settings (current defaults) |
|---|---|---|
| 1. Gatekeeper | cosine over magnets and description, `both = max(magnets, description)`, per skill name | Qwen3-Embedding-4B, query mode, routing instruction; top 10 |
| 2. Decider | reranker over the top 10, reading `name: description` | Qwen3-Reranker-4B, instruction B, no previous-turn context; offer if p(yes) > 0.5 |

Magnets are optional per skill (a magnets file keyed by skill name); a skill without magnets is scored on its
description alone. Curation (rule 9, by criterion) is applied by the app later; the first version does not filter.

## Layers

```
skill_routers/
  core/        harness-agnostic: settings, catalog, encode (today a Triton backend), router, worker, journal
  modes/       the coupling base class and its modes (Shadow now; Hint, Context, Announce later)
  harness/
    hermes/    adapter: register(ctx) maps Hermes hooks onto the coupling's application points
```

### Application points (the coupling base class)

Each point is a method with a no-op default. A harness adapter calls them; a mode overrides the ones it uses.

| Point | Hermes source | May return |
|---|---|---|
| `on_turn(turn)` | `pre_llm_call` (once per user message) | text to add to this turn's user message, or None |
| `on_step(step)` | `pre_api_request` (every model call in the turn) | nothing (observe) |
| `on_skill_request(req)` | `pre_tool_call` on `skill_view` | a veto, or None |
| `rewrite_skill_request(req)` | `tool_request` middleware on `skill_view` | new arguments, or None |
| `on_skill_result(res)` | `post_tool_call` on `skill_view` / `skills_list` | nothing |
| `on_skill_loaded(ev)` | `on_skill_lifecycle` (action `loaded`) | nothing |
| `system_section()` | `register_system_prompt_section` (fixed per session) | text, or None |
| `on_turn_end(ev)` | `on_session_end` (Hermes fires it at the end of each turn) | nothing |
| `on_session_end(ev)` | `on_session_finalize` | nothing (flush) |

The journal lives in the base class, so every mode records the same facts and modes can be compared.

### Modes

| Mode | What it does | Status |
|---|---|---|
| Shadow | routes every turn in the background; returns nothing | first |
| Hint | waits for the router within a budget; adds a short, configurable hint naming 1-3 skills, or "no skill fits" | next |
| Context | puts the chosen skill's body into the turn | later |
| Announce | fixed system-prompt rule: on a signal, the model calls `skill_view` with an empty name; the plugin answers it | later |

## Never at the session's expense

- Hooks never block in Shadow: `on_turn` puts the turn on a queue and returns None at once. A long-lived worker
  (one thread, its own pool) does the encoding and reranking.
- A mode that must wait (Hint) waits only up to its budget; past it, the turn goes on without a hint and the
  worker still finishes and records.
- The plugin never loads or unloads a model on the inference server. If a model is not READY, the turn is recorded as
  `unavailable` for that level and skipped.
- Any error inside the plugin is caught and recorded; Hermes is never handed an exception.

## Encode

`core/encode.py` (`Encode`) talks to the inference server: model readiness, embeddings, reranking. Today it
speaks Triton's KServe v2 HTTP only, and the Qwen3 formats (query instruction, raw documents, reranker
instruction B) are fixed in it. Planned: an interface with backends (Triton, OpenAI-compatible
`/v1/embeddings` + `/rerank`, hosted APIs, optional in-process) and a per-model profile carrying those formats.
The `triton_url` setting will be renamed when that lands.

## Catalog

Built from Hermes' own helpers (`tools.skills_tool.find_all_skills`): `name` is the `load_name` that `skill_view`
accepts, and disabled, shadowed and other-platform skills are already out. Description vectors are cached on disk
in the plugin data dir, one cache per embedder, keyed by a hash of each text, so a restart re-encodes only what
changed.

The scan happens once per process: at registration the coupling starts it in the background (`warm()`) if the
embedder is ready; otherwise the first routed turn builds it. Re-syncing when skills change while the process
runs is deferred.

## Journal (what Shadow records)

JSON lines in `<hermes home>/plugin-data/skill-routers/journal/`, one file per day:

- `route`: session, turn, message hash and length (never the text), top 10 by `both` with scores, p(yes) per
  candidate, the offer (or silence) and its reason, latency per stage, and which levels were unavailable.
- `skill_request` / `skill_result`: every `skill_view` call, its name, whether it failed, and `skills_list` calls.
- `skill_loaded`: successful loads from the lifecycle hook.
- `step`: model calls per turn.

## Settings

Under `plugins.entries.skill-routers.settings` in Hermes' `config.yaml` (all optional):

| Key | Default | Meaning |
|---|---|---|
| `mode` | `shadow` | which mode runs |
| `triton_url` | `https://triton.lab.home.arpa` | inference server |
| `ca_file` | `""` | CA bundle for the server's certificate |
| `embedder` / `reranker` | `qwen3-embedding-4b` / `qwen3-reranker-4b` | model names on the server |
| `top_k` | `10` | candidates passed to the reranker |
| `threshold` | `0.5` | offer if p(yes) is above this |
| `magnets_file` | `""` | JSONL with `name`, `requests_en`, `requests_pt` |
| `hint_template` | (Hint mode) | text of the hint |
| `budget_ms` | (Hint mode) | how long a turn may wait for the router |

## Packaging

uv project, src layout, Python >= 3.11, one runtime dependency (numpy). Installed as a pip package, Hermes finds
it through the `hermes_agent.plugins` entry point. `plugin/skill-routers/` is a thin directory wrapper
(`plugin.yaml` + `__init__.py`) for `hermes plugins doctor` and for directory installs. Publishing (git, PyPI,
Hermes store) waits until the alpha is stable.
