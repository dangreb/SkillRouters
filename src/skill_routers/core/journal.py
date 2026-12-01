"""Append-only JSONL journal, one file per UTC day. Never stores message text: only a hash and the length."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any


def fingerprint(text: str) -> dict[str, Any]:
    text = text or ""
    return {"msg_sha": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], "msg_chars": len(text)}


class Journal:
    def __init__(self, directory: Path | None):
        self.dir = directory
        self.lock = threading.Lock()

    def write(self, kind: str, **fields: Any) -> None:
        if self.dir is None:
            return
        rec = {"t": round(time.time(), 3), "kind": kind, **fields}
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        with self.lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.dir / f"{time.strftime('%Y-%m-%d', time.gmtime())}.jsonl", "a", encoding="utf-8") as f:
                f.write(line)
