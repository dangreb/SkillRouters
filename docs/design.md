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

Pending (user, 2026-12-08): when magnet generation moves into the plugin, its action vocabulary (the `action`
enum in the magnet prompt and schema) must be a setting, not a constant. The vocabulary built on the acervo
proved too narrow for SkillsBench: 74 of 202 skills chose verbs outside it. The list must be configurable per
install, with the study's current list (prompt v6.1, schema v4.1, 37 verbs including `other`) as the default.

Pending (user, 2026-12-09): the repeller judge labels each skill's content (`content_flags`: promotional,
embedded_instructions, harmful). On catalog A it flagged `godmode` and `obliteratus` as harmful. The user wants
those labels kept and used later through plugin settings: configurable exclusions (for example, leave out
skills flagged harmful) and a way for the user to mark a skill "trusted", which overrides a flag. Not now. Caution: on catalog A, 13 of 29
skills regenerated with almost the same input changed `description_fit` or `content_flags` (the backend takes
no seed). A full repeat run on catalog A measured it:
- `description_fit` agreement 80% (κ 0.39), `content_flags` 85% (κ 0.35);
- `harmful` stable, `promotional` mostly stable, `embedded_instructions` agrees about 1 in 5 times.
Settings should rely on a vote over runs (for example 2 of 3), never on one run.

Idea for later (user, 2026-12-09): a "magnet bank" in the plugin. The plugin would hold several magnet sets for
the same catalog side by side (for example from different generators or settings) and pick or compare them,
instead of the single `magnets_file`. The SkillsBench study already works this way in Helix: one label and one
vector index per set (`Magnet`, `Magnet_luna`, `Magnet_lunalow`), all linked to the same Skill nodes. Nothing is
designed yet.

Held design changes (user, 2026-12-09). Both are on hold until a harder public scenario has been defined and
tested. The reason: on SkillsBench the magnets only change which skills reach level 2, and the gold skill already
reaches it in 86/87 tasks, so their level-2 effect can't be read there.

- **Magnets in the reranker.** The reranker document would carry a few of the skill's magnets as well as
  `name: description`, so the magnets act where the remaining errors are.
- **Negative pole of magnets.** A second judge pass would write requests that should not lead to the skill.
  Four cases, and where each fits:
  - A name or description that misleads relative to the body: repellers fit well, since the judge reads the
    body.
  - Disambiguation between similar skills: repellers fit best, but the judge must see the skill together with
    its nearest neighbours, not one skill per call.
  - Skills that are too generic: better as a per-skill specificity label applied by one criterion to the whole
    catalog.
  - Improper, malicious or advertising content: a curation flag that the rule acts on, not a distance in the
    embedding.

  Repellers would act first at level 1, as a margin between the nearest magnet and the nearest repeller.
  Writing "not for: …" into the reranker document is risky, because rerankers tend to ignore negation and may
  reward the shared words instead.

  Update (2026-12-09, development sets, Qwen3-0.6B pair): the second pass now follows repel prompt v2 (schema
  v2.1). It asks when a skill should not be selected, and returns:
  - the skill's conditions;
  - one affirmative scope line (`applies_when`, which may not use "not", "skip" and the like);
  - minimal-pair repellers;
  - the two labels.

  Results so far:
  - Level-1 repellers, as score = both − max(0, r − m), added 0–2 hits and cut recall@10 from 0.946 to 0.916.
    They are **discarded** as a level-1 mechanism and kept as data only.
  - The `applies_when` line in the reranker document helped (matched hits 75 → 80).
  - All magnets in the document ("magall") helped the most: matched hits 75 → 80, held-out false offers
    29 → 11 out of 156.
  The Qwen3-4B pair is pending. The live scenarios are in `bench/plans/scenarios.md`.

  Decision (user, 2026-12-11): **repellers are abandoned.** On catalog A (60 judged messages, short and
  conversational, with near-duplicate skills), magall + repellers was identical to magall. Fine-tuning has lost
  priority, so they are not kept as training data either. The generated sets stay in the history. The
  `applies_when` line, a by-product of the same pass, is still under test in the magall + applies row.

Offer threshold in production (direction, 2026-12-11; not yet tested): the offer signal is G3 n2 (top skill
against the "none" null document). It separated better than p(yes) on every set. Its matched cut moved from
about 2 (acervo, SkillsBench) to 3–4 (catalog A), so no fixed number transfers. The matched cut in the study
tables is an evaluation tool, tuned on labels, not a production setting. Direction:
1. Start conservative: silence first, the entry posture.
2. In shadow mode, record the distribution of G3 scores on the user's own messages and catalog. Set the
   threshold by a target offer rate (for example the top 5–10% of observed scores; most messages need no skill).
   This needs no labels.
3. After shadow mode, nudge the threshold with session outcomes, such as offers taken or ignored.
Testable offline with the existing sets: calibrate by quantile on one set and measure on another.

## Packaging

uv project, src layout, Python >= 3.11, one runtime dependency (numpy). Installed as a pip package, Hermes finds
it through the `hermes_agent.plugins` entry point. `plugin/skill-routers/` is a thin directory wrapper
(`plugin.yaml` + `__init__.py`) for `hermes plugins doctor` and for directory installs. Publishing (git, PyPI,
Hermes store) waits until the alpha is stable.
