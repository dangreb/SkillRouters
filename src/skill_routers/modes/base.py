"""The coupling base class: every application point a harness can offer, each a no-op by default, plus the
journal every mode shares. A harness adapter calls these methods; a mode overrides the ones it uses.

The base already routes each turn in the background and journals the decision, so every mode measures the
same facts. Nothing here may raise into the harness or block a hook beyond a mode's own budget.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from ..core.catalog import IndexedCatalog, Skill
from ..core.journal import Journal, fingerprint
from ..core.router import Decision, Router
from ..core.settings import Settings
from ..core._encode import ModelUnavailable, Encode
from ..core.worker import Worker

STATE_TTL_S = 30.0


@dataclass
class Turn:
    session_id: str
    turn_id: str
    message: str
    platform: str = ""
    is_first_turn: bool = False


@dataclass
class SkillRequest:
    session_id: str
    tool: str                 # skill_view, skills_list
    args: dict = field(default_factory=dict)
    task_id: str = ""


@dataclass
class SkillResult(SkillRequest):
    ok: bool = True
    duration_ms: Optional[int] = None


class Coupling:
    name = "base"

    def __init__(self, settings: Settings, *, skills: Callable[[], Iterable[Skill]],
                 data_dir: Optional[Path], triton: Optional[Encode] = None):
        self.s = settings
        self.skills_source = skills
        self.data_dir = data_dir
        self.journal = Journal(data_dir / "journal" if data_dir else None)
        self.worker = Worker(on_error=lambda label, exc: self.journal.write(
            "error", job=label, error=type(exc).__name__, detail=str(exc)[:300]))
        self.encode = triton or Encode(settings.triton_url, ca_file=settings.ca_file, timeout_s=settings.timeout_s)
        self._router: Optional[Router] = None
        self._router_lock = threading.Lock()
        self._states: tuple[float, dict[str, str]] = (0.0, {})

    # ---- application points (no-ops by default) -------------------------------------------------------
    def on_turn(self, turn: Turn) -> Optional[str]:
        """Before the model call of a user message. Return text to add to this turn's message, or None."""
        self.start_route(turn)
        return None

    def on_step(self, session_id: str, turn_id: str, step: int) -> None:
        """Each model call within the turn (observe only)."""
        self.journal.write("step", session=session_id, turn=turn_id, step=step)

    def on_skill_request(self, req: SkillRequest) -> Optional[dict]:
        """The agent asked for a skill tool. Return {"block": message} to veto, or None."""
        self.journal.write("skill_request", session=req.session_id, tool=req.tool, name=req.args.get("name"),
                           task=req.task_id)
        return None

    def rewrite_skill_request(self, req: SkillRequest) -> Optional[dict]:
        """Return replacement arguments for the skill tool call, or None to leave it."""
        return None

    def on_skill_result(self, res: SkillResult) -> None:
        self.journal.write("skill_result", session=res.session_id, tool=res.tool, name=res.args.get("name"),
                           ok=res.ok, ms=res.duration_ms, task=res.task_id)

    def on_skill_loaded(self, session_id: str, name: str, **facts: Any) -> None:
        self.journal.write("skill_loaded", session=session_id, name=name, **facts)

    def system_section(self) -> Optional[str]:
        """Fixed text for the system prompt (same for the whole session), or None."""
        return None

    def on_turn_end(self, session_id: str, turn_id: str, **facts: Any) -> None:
        self.journal.write("turn_end", session=session_id, turn=turn_id, **facts)

    def on_session_end(self, session_id: str) -> None:
        self.journal.write("session_end", session=session_id)

    def warm(self) -> None:
        """Build the catalog in the background, if the embedder is up, so the first turn finds it ready."""
        def run():
            if self.model_states().get(self.s.embedder) == "READY":
                self.router()
        self.worker.submit("warm", run)

    def close(self) -> None:
        self.worker.shutdown(wait=False)

    # ---- shared machinery ------------------------------------------------------------------------------
    def start_route(self, turn: Turn) -> Future:
        """Route the turn on the worker and journal the decision; returns the future (Decision or None)."""
        submitted = time.perf_counter()
        return self.worker.submit("route", self._route_and_journal, turn, submitted)

    def model_states(self) -> dict[str, str]:
        at, states = self._states
        if time.monotonic() - at > STATE_TTL_S:
            states = self.encode.states([self.s.embedder, self.s.reranker])
            self._states = (time.monotonic(), states)
        return states

    def router(self) -> Router:
        with self._router_lock:
            if self._router is None:
                t0 = time.perf_counter()
                skills = list(self.skills_source())
                emb = lambda texts, query: self.encode.embed(self.s.embedder, texts, query=query)
                cat = IndexedCatalog.build(skills, encode_doc=lambda t: emb(t, False),
                                           encode_query=lambda t: emb(t, True),
                                           # one cache per embedder: vectors of two models never mix
                                           cache_dir=self.data_dir / "vectors" / self.s.embedder
                                           if self.data_dir else None)
                self._router = Router(cat, embed_query=lambda t: emb(t, True),
                                      rerank=lambda q, d: self.encode.rerank(self.s.reranker, q, d),
                                      top_k=self.s.top_k, threshold=self.s.threshold)
                self.journal.write("catalog", skills=len(skills), magnets=int(len(cat.magnet_owner)),
                                   with_magnets=int(len(set(cat.magnet_owner.tolist()))),
                                   ms=round((time.perf_counter() - t0) * 1000, 1))
            return self._router

    def _route_and_journal(self, turn: Turn, submitted: float) -> Optional[Decision]:
        base = {"session": turn.session_id, "turn": turn.turn_id, "mode": self.name, "platform": turn.platform,
                "first_turn": turn.is_first_turn, **fingerprint(turn.message)}
        states = self.model_states()
        if states.get(self.s.embedder) != "READY":
            self.journal.write("route", **base, offer=None, reason="level1_unavailable")
            return None
        level2 = states.get(self.s.reranker) == "READY"
        queued_ms = round((time.perf_counter() - submitted) * 1000, 1)
        try:
            d = self.router().route(turn.message, level2=level2)
        except ModelUnavailable as exc:
            self.journal.write("route", **base, offer=None, reason=f"unavailable:{exc}")
            return None
        if not level2:
            d.reason = "level2_unavailable"
        self.journal.write("route", **base, offer=d.offer, reason=d.reason, ms={"queued": queued_ms, **d.ms},
                           candidates=[c.__dict__ for c in d.candidates])
        return d
