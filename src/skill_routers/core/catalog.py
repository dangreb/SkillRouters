"""The skill catalog the router scores: names the harness can load, descriptions, optional magnets.

Vectors are cached on disk (one .npz per kind), keyed by a hash of each text, so only changed texts are
re-encoded.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np


@dataclass(frozen=True)
class Skill:
    name: str                       # exactly what the harness's load call accepts
    description: str
    magnets: tuple[str, ...] = ()   # example requests (query side)


def load_magnets(path: str | Path) -> dict[str, tuple[str, ...]]:
    """JSONL rows with ``name`` and ``requests_en`` / ``requests_pt``; several rows per name are merged."""
    out: dict[str, list[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        name = str(r.get("name", "")).strip()
        if name:
            out.setdefault(name, []).extend(r.get("requests_en", []) + r.get("requests_pt", []))
    return {k: tuple(dict.fromkeys(v)) for k, v in out.items()}


def _h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


class VectorCache:
    def __init__(self, path: Path | None):
        self.path = path
        self.vec: dict[str, np.ndarray] = {}
        if path and path.exists():
            with np.load(path) as z:
                self.vec = {k: z[k] for k in z.files}

    def get_many(self, texts: list[str], encode: Callable[[list[str]], np.ndarray]) -> np.ndarray:
        keys = [_h(t) for t in texts]
        todo = sorted({k: t for k, t in zip(keys, texts) if k not in self.vec}.items())
        if todo:
            new = encode([t for _, t in todo])
            self.vec.update({k: new[i] for i, (k, _) in enumerate(todo)})
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp.npz")
                np.savez(tmp, **{k: self.vec[k] for k in set(keys)})
                tmp.replace(self.path)
        return np.stack([self.vec[k] for k in keys]) if keys else np.zeros((0, 0), dtype=np.float32)


@dataclass
class IndexedCatalog:
    skills: list[Skill]
    desc: np.ndarray                                   # skills x dim
    magnet_vecs: np.ndarray                            # magnets x dim
    magnet_owner: np.ndarray                           # magnets -> skill index
    by_name: dict[str, int] = field(default_factory=dict)

    @classmethod
    def build(cls, skills: Iterable[Skill], *, encode_doc, encode_query, cache_dir: Path | None) -> "IndexedCatalog":
        skills = list(skills)
        desc = VectorCache(cache_dir / "desc.npz" if cache_dir else None).get_many(
            [s.description or s.name for s in skills], encode_doc)
        pairs = [(i, m) for i, s in enumerate(skills) for m in s.magnets]
        mags = VectorCache(cache_dir / "magnets.npz" if cache_dir else None).get_many(
            [m for _, m in pairs], encode_query) if pairs else np.zeros((0, desc.shape[1]), dtype=np.float32)
        return cls(skills, desc, mags, np.array([i for i, _ in pairs], dtype=int),
                   {s.name: i for i, s in enumerate(skills)})
