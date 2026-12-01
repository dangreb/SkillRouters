"""Level 1 (both = max(magnets, description), top k) and level 2 (reranker gate). One skill or silence."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .catalog import IndexedCatalog


@dataclass
class Candidate:
    name: str
    both: float
    magnets: Optional[float]
    description: float
    p_yes: Optional[float] = None


@dataclass
class Decision:
    offer: Optional[str]                 # the skill to offer, or None (silence)
    reason: str                          # "gate", "below_threshold", "level2_unavailable", ...
    candidates: list[Candidate] = field(default_factory=list)
    ms: dict[str, float] = field(default_factory=dict)


class Router:
    def __init__(self, catalog: IndexedCatalog, *, embed_query, rerank, top_k: int = 10, threshold: float = 0.5):
        self.cat, self.embed_query, self.rerank = catalog, embed_query, rerank
        self.top_k, self.threshold = top_k, threshold

    def level1(self, q: np.ndarray) -> list[Candidate]:
        desc = self.cat.desc @ q
        mag = np.full(len(self.cat.skills), -np.inf, dtype=np.float32)
        if len(self.cat.magnet_owner):
            np.maximum.at(mag, self.cat.magnet_owner, self.cat.magnet_vecs @ q)
        both = np.maximum(mag, desc)
        top = np.argsort(-both, kind="stable")[: self.top_k]
        return [Candidate(self.cat.skills[i].name, round(float(both[i]), 4),
                          None if np.isinf(mag[i]) else round(float(mag[i]), 4), round(float(desc[i]), 4))
                for i in top]

    def route(self, message: str, *, level2: bool = True) -> Decision:
        t0 = time.perf_counter()
        q = self.embed_query([message])[0]
        t1 = time.perf_counter()
        cands = self.level1(q)
        ms = {"embed": round((t1 - t0) * 1000, 1), "level1": round((time.perf_counter() - t1) * 1000, 1)}
        if not level2:
            return Decision(None, "level2_off", cands, ms)
        t2 = time.perf_counter()
        docs = [f"{c.name}: {self.cat.skills[self.cat.by_name[c.name]].description}" for c in cands]
        p = self.rerank(message, docs)
        ms["rerank"] = round((time.perf_counter() - t2) * 1000, 1)
        for c, v in zip(cands, p):
            c.p_yes = round(float(v), 5)
        best = max(cands, key=lambda c: c.p_yes or 0.0, default=None)
        if best is None or (best.p_yes or 0.0) <= self.threshold:
            return Decision(None, "below_threshold", cands, ms)
        return Decision(best.name, "gate", cands, ms)
