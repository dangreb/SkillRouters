import json
import time

import numpy as np

from skill_routers.core.catalog import IndexedCatalog, Skill, load_magnets
from skill_routers.core.router import Router
from skill_routers.core.settings import Settings
from skill_routers.modes import Shadow, Turn

VOCAB = ["image", "sql", "debug", "slides", "weather"]


def vec(text):
    v = np.array([text.lower().count(w) for w in VOCAB], dtype=np.float32) + 0.01
    return v / np.linalg.norm(v)


def enc(texts):
    return np.stack([vec(t) for t in texts])


SKILLS = [Skill("imagegen", "make an image", ("draw an image for me",)),
          Skill("sql-queries", "write sql", ()),
          Skill("debug", "debug a crash", ("debug this debug error",))]


def catalog(tmp_path=None):
    return IndexedCatalog.build(SKILLS, encode_doc=enc, encode_query=enc, cache_dir=tmp_path)


def test_level1_both_is_max_of_routes():
    r = Router(catalog(), embed_query=enc, rerank=lambda q, d: np.zeros(len(d)), top_k=3)
    c = {x.name: x for x in r.level1(vec("debug"))}
    assert c["debug"].both == max(c["debug"].magnets, c["debug"].description)
    assert c["sql-queries"].magnets is None


def test_gate_offers_only_above_threshold():
    hi = Router(catalog(), embed_query=enc, rerank=lambda q, d: np.array([0.9] + [0.1] * (len(d) - 1)))
    lo = Router(catalog(), embed_query=enc, rerank=lambda q, d: np.full(len(d), 0.4))
    assert hi.route("draw an image").offer == "imagegen"
    d = lo.route("draw an image")
    assert d.offer is None and d.reason == "below_threshold"


def test_vector_cache_reencodes_only_new_texts(tmp_path):
    calls = []
    def counting(texts):
        calls.append(list(texts))
        return enc(texts)
    IndexedCatalog.build(SKILLS, encode_doc=counting, encode_query=counting, cache_dir=tmp_path)
    calls.clear()
    IndexedCatalog.build(SKILLS + [Skill("slides", "make slides")], encode_doc=counting, encode_query=counting,
                         cache_dir=tmp_path)
    assert calls == [["make slides"]]


def test_load_magnets_merges_rows(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [{"name": "a", "requests_en": ["x"], "requests_pt": ["y"]},
                                                  {"name": "a", "requests_en": ["x", "z"]}]), encoding="utf-8")
    assert load_magnets(p) == {"a": ("x", "y", "z")}


class FakeTriton:
    def __init__(self, states):
        self._states = states
    def states(self, models):
        return {m: self._states.get(m, "UNAVAILABLE") for m in models}
    def embed(self, model, texts, *, query):
        return enc(texts)
    def rerank(self, model, query, docs, instruction=None):
        return np.array([0.9 if "image" in d else 0.1 for d in docs])


def journal_lines(tmp_path):
    return [json.loads(l) for f in (tmp_path / "journal").glob("*.jsonl") for l in f.read_text().splitlines()]


def test_shadow_returns_nothing_and_journals_without_text(tmp_path):
    s = Shadow(Settings(), skills=lambda: SKILLS, data_dir=tmp_path,
               triton=FakeTriton({"qwen3-embedding-4b": "READY", "qwen3-reranker-4b": "READY"}))
    assert s.on_turn(Turn("s1", "t1", "please draw an image")) is None
    s.worker.shutdown(wait=True)
    routes = [r for r in journal_lines(tmp_path) if r["kind"] == "route"]
    assert routes[0]["offer"] == "imagegen" and routes[0]["msg_chars"] == len("please draw an image")
    assert "please draw an image" not in json.dumps(journal_lines(tmp_path))


def test_shadow_records_unavailable_models_and_never_raises(tmp_path):
    s = Shadow(Settings(), skills=lambda: SKILLS, data_dir=tmp_path, triton=FakeTriton({}))
    assert s.on_turn(Turn("s1", "t1", "hello")) is None
    s.worker.shutdown(wait=True)
    assert [r["reason"] for r in journal_lines(tmp_path) if r["kind"] == "route"] == ["level1_unavailable"]


def test_settings_coerce_and_ignore_bad_values():
    s = Settings.from_mapping({"top_k": "5", "threshold": "x", "unknown": 1})
    assert s.top_k == 5 and s.threshold == 0.5
