"""Client for the two models (KServe v2 HTTP). It never loads or unloads a model.

Encoding follows the study (U-007): skill descriptions are encoded as documents (raw text, no instruction);
messages and magnets are encoded in query mode, with the routing instruction.
"""
from __future__ import annotations

import json
import ssl
import urllib.error
import urllib.request
from typing import Sequence

import numpy as np

ROUTING_TASK = "Given a user's request to an AI agent, retrieve the agent skill that fulfils it"
RERANK_INSTRUCTION_B = (
    "Given a message a user sent to an AI assistant, judge whether the assistant should load this agent skill "
    "now. Most messages need no skill: answer yes only if the skill does the work the message asks for, not "
    "if it merely shares the topic. A skill bound to a product, service or vendor needs that product to be "
    "involved in the message")


class ModelUnavailable(RuntimeError):
    """The model is not READY on the server (the plugin never loads it)."""


## TODO: We built this neat client to interface with our Triton Inference Server
## TODO: Deliverable suit is comming soon, with more sensible contraptions


class Encode:
    def __init__(self, url: str, *, ca_file: str = "", timeout_s: float = 30.0):
        self.url = url.rstrip("/")
        self.timeout = timeout_s
        self.ctx = ssl.create_default_context(cafile=ca_file) if ca_file else ssl.create_default_context()

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout, context=self.ctx) as r:
            raw = r.read()
            return json.loads(raw) if raw else {}

    def ready(self, model: str) -> bool:
        """GET /v2/models/<model>/ready: 200 when loaded. The repository index (model control) is usually not
        exposed through a public proxy, so it is not used."""
        try:
            with urllib.request.urlopen(f"{self.url}/v2/models/{model}/ready", timeout=self.timeout,
                                        context=self.ctx) as r:
                return r.status == 200
        except urllib.error.HTTPError:
            return False

    def states(self, models: Sequence[str]) -> dict[str, str]:
        return {m: "READY" if self.ready(m) else "UNAVAILABLE" for m in models}

    def embed(self, model: str, texts: Sequence[str], *, query: bool, batch: int = 16) -> np.ndarray:
        out = []
        for s in range(0, len(texts), batch):
            chunk = [f"Instruct: {ROUTING_TASK}\nQuery:{t}" if query else t for t in texts[s:s + batch]]
            body = {"inputs": [{"name": "TEXT", "datatype": "BYTES", "shape": [len(chunk), 1], "data": chunk}]}
            o = self._post(f"/v2/models/{model}/infer", body)["outputs"][0]
            out.append(np.asarray(o["data"], dtype=np.float32).reshape(o["shape"]))
        v = np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True) if len(v) else v

    def rerank(self, model: str, query: str, docs: Sequence[str],
               instruction: str = RERANK_INSTRUCTION_B) -> np.ndarray:
        n = len(docs)
        col = lambda xs: {"datatype": "BYTES", "shape": [n, 1], "data": list(xs)}
        body = {"inputs": [{"name": "QUERY", **col([query] * n)}, {"name": "DOCUMENT", **col(docs)},
                           {"name": "INSTRUCTION", **col([instruction] * n)}]}
        o = self._post(f"/v2/models/{model}/infer", body)["outputs"][0]
        return np.asarray(o["data"], dtype=np.float32).reshape(-1)
