"""Maps Hermes hooks onto the coupling's application points.

| Hermes                                  | Coupling                          |
|-----------------------------------------|-----------------------------------|
| pre_llm_call (once per user message)    | on_turn -> {"context": text}      |
| pre_api_request (every model call)      | on_step                           |
| pre_tool_call on skill_view/skills_list | on_skill_request -> block         |
| post_tool_call on the same tools        | on_skill_result                   |
| on_skill_lifecycle, action "loaded"     | on_skill_loaded                   |
| on_session_end (fires at turn end)      | on_turn_end                       |
| on_session_finalize                     | on_session_end                    |

Every callback accepts **kwargs (Hermes adds payload fields additively) and swallows its own errors.
The skill catalog comes from Hermes' own helpers, so names are exactly what skill_view accepts.
"""
from __future__ import annotations

import json
import logging
from dataclasses import fields
from pathlib import Path
from typing import Any, Optional

from ...core.catalog import Skill, load_magnets
from ...core.settings import Settings
from ...modes import MODES
from ...modes.base import Coupling, SkillRequest, SkillResult, Turn

logger = logging.getLogger(__name__)
PLUGIN_ID = "skill-routers"
SKILL_TOOLS = {"skill_view", "skills_list"}


def _norm(name: str) -> str:
    """The study's variant-aware key (U-007): used only to attach magnets to Hermes names."""
    return str(name).split(":")[-1].strip().lower().replace("_", "-").replace(" ", "-")


def _text(message: Any) -> str:
    if isinstance(message, str):
        return message
    if isinstance(message, list):           # multimodal content parts
        return "\n".join(str(p.get("text", "")) for p in message if isinstance(p, dict) and p.get("type") == "text")
    return "" if message is None else str(message)


def _settings(ctx) -> Settings:
    raw = {}
    for f in fields(Settings):
        try:
            v = ctx.get_config(f.name, default=None)
        except Exception:
            v = None
        if v is not None:
            raw[f.name] = v
    return Settings.from_mapping(raw)


def _data_dir() -> Optional[Path]:
    try:
        from plugins.plugin_storage import plugin_data_dir
        return Path(plugin_data_dir(PLUGIN_ID))
    except Exception:
        logger.debug("skill-routers: no plugin data dir; journal off", exc_info=True)
        return None


def _skills_source(settings: Settings):
    def load() -> list[Skill]:
        from tools.skills_tool import find_all_skills
        magnets = {}
        if settings.magnets_file:
            magnets = {_norm(k): v for k, v in load_magnets(settings.magnets_file).items()}
        return [Skill(s["name"], s.get("description") or "", magnets.get(_norm(s["name"]), ()))
                for s in find_all_skills()]
    return load


def _guard(fn):
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:
            logger.debug("skill-routers hook %s failed", fn.__name__, exc_info=True)
            return None
    wrapped.__name__ = fn.__name__
    return wrapped


def build(ctx) -> Coupling:
    s = _settings(ctx)
    mode = MODES.get(s.mode, MODES["shadow"])
    return mode(s, skills=_skills_source(s), data_dir=_data_dir())


def register(ctx) -> None:
    c = build(ctx)
    steps: dict[str, int] = {}

    @_guard
    def pre_llm_call(session_id="", turn_id="", user_message=None, is_first_turn=False, platform="", **_):
        text = c.on_turn(Turn(session_id, turn_id, _text(user_message), platform, bool(is_first_turn)))
        return {"context": text} if text else None

    @_guard
    def pre_api_request(session_id="", turn_id="", **_):
        steps[turn_id] = steps.get(turn_id, 0) + 1
        c.on_step(session_id, turn_id, steps[turn_id])

    @_guard
    def pre_tool_call(tool_name="", args=None, task_id="", session_id="", **_):
        if tool_name not in SKILL_TOOLS:
            return None
        verdict = c.on_skill_request(SkillRequest(session_id, tool_name, dict(args or {}), task_id))
        if verdict and verdict.get("block"):
            return {"action": "block", "message": str(verdict["block"])}
        return None

    @_guard
    def post_tool_call(tool_name="", args=None, result="", task_id="", duration_ms=None, session_id="", **_):
        if tool_name not in SKILL_TOOLS:
            return None
        ok = True
        try:
            ok = json.loads(result).get("success", True) is not False
        except Exception:
            pass
        c.on_skill_result(SkillResult(session_id, tool_name, dict(args or {}), task_id, ok, duration_ms))

    @_guard
    def on_skill_lifecycle(action="", skill_name="", session_id="", use_count=None, reused=None, **_):
        if action == "loaded":
            c.on_skill_loaded(session_id, skill_name, use_count=use_count, reused=reused)

    @_guard
    def on_session_end(session_id="", turn_id="", completed=None, interrupted=None, **_):
        steps.pop(turn_id, None)
        c.on_turn_end(session_id, turn_id, completed=completed, interrupted=interrupted)

    @_guard
    def on_session_finalize(session_id="", **_):
        c.on_session_end(session_id)

    for name, fn in [("pre_llm_call", pre_llm_call), ("pre_api_request", pre_api_request),
                     ("pre_tool_call", pre_tool_call), ("post_tool_call", post_tool_call),
                     ("on_skill_lifecycle", on_skill_lifecycle), ("on_session_end", on_session_end),
                     ("on_session_finalize", on_session_finalize)]:
        ctx.register_hook(name, fn)

    section = c.system_section()
    if section:
        ctx.register_system_prompt_section("skill-routers", section)
    c.warm()
