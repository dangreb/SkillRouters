"""Plugin settings, read from a plain mapping (the harness supplies it)."""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping

DEFAULT_HINT = ("Skills that may fit this message: {skills}. "
                "Load one with skill_view only if it does the work the message asks for.")


@dataclass(frozen=True)
class Settings:
    mode: str = "shadow"
    triton_url: str = "https://triton.lab.home.arpa"
    ca_file: str = ""
    embedder: str = "qwen3-embedding-4b"
    reranker: str = "qwen3-reranker-4b"
    top_k: int = 10
    threshold: float = 0.5
    magnets_file: str = ""
    timeout_s: float = 30.0
    hint_template: str = DEFAULT_HINT
    budget_ms: int = 1500

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "Settings":
        """Known keys only, each coerced to the field's type; a bad value keeps the default."""
        raw = raw or {}
        out = {}
        for f in fields(cls):
            if f.name not in raw or raw[f.name] is None:
                continue
            kind = type(getattr(cls, f.name))
            try:
                out[f.name] = kind(raw[f.name])
            except (TypeError, ValueError):
                pass
        return cls(**out)
