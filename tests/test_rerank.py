"""retrieval/rerank.py: ordering, pool size, cache and wiring, all without a model;
one Postgres-backed factory check (fixture `pg`)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import psycopg
import pytest

from evals.config import RunConfig, load_config
from evals.run import _fmt_retrieval
from ingest.embed import HashEmbedder
from ingest.index import index_corpus
from retrieval import rerank as rr
from retrieval.base import Hit
from retrieval.factory import build_retriever
from retrieval.rerank import CachedReranker, RerankedRetriever, get_reranker

FIXTURES = Path(__file__).parent / "fixtures" / "corpus"


def _hit(cid: str, text: str, score: float = 0.0) -> Hit:
    return Hit(chunk_id=cid, doc_id=cid.split("#")[0], score=score, text=text)


class _Base:
    def __init__(self, hits: list[Hit]) -> None:
        self.hits = hits
        self.calls: list[int] = []

    @property
    def name(self) -> str:
        return "base"

    def search(self, query: str, top_k: int) -> list[Hit]:
        self.calls.append(top_k)
        return self.hits[:top_k]


class _LengthScorer:
    """Deterministic stand-in: longer text scores higher. Counts calls."""

    calls = 0

    @property
    def name(self) -> str:
        return "len"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        type(self).calls += 1
        return [float(len(t)) for t in texts]


def test_reranked_retriever_reorders_pool_and_truncates() -> None:
    base = _Base([_hit("d#c0", "a"), _hit("d#c1", "ccc"), _hit("d#c2", "bb"), _hit("d#c3", "ccc")])
    r = RerankedRetriever(base, _LengthScorer(), candidates=3)
    out = r.search("q", top_k=2)
    assert base.calls == [3]  # pool = candidates, not top_k
    assert [h.chunk_id for h in out] == ["d#c1", "d#c2"]  # d#c3 never entered the pool
    assert out[0].score == 3.0 and out[1].score == 2.0
    # ties keep the base's order
    base2 = _Base([_hit("z#c0", "xx"), _hit("a#c0", "yy")])
    assert [h.chunk_id for h in RerankedRetriever(base2, _LengthScorer(), 5).search("q", 2)] == [
        "z#c0",
        "a#c0",
    ]
    assert base2.calls == [5]  # pool never below top_k... and never below candidates
    assert RerankedRetriever(base, _LengthScorer(), 1).search("q", top_k=4) and base.calls[-1] == 4
    assert RerankedRetriever(_Base([]), _LengthScorer(), 5).search("q", 3) == []
    assert "len" in r.name and "base" in r.name and "3" in r.name
    with pytest.raises(ValueError):
        RerankedRetriever(base, _LengthScorer(), 0)


def test_cached_reranker_hits_on_repeat_and_keys_on_query(tmp_path: Path) -> None:
    inner = _LengthScorer()
    _LengthScorer.calls = 0
    c = CachedReranker(inner, cache_dir=tmp_path)
    assert c.score("q", ["aa", "b", "aa"]) == [2.0, 1.0, 2.0]
    assert (c.hits, c.misses, _LengthScorer.calls) == (0, 2, 1)
    assert c.score("q", ["aa", "b"]) == [2.0, 1.0]
    assert (c.hits, c.misses, _LengthScorer.calls) == (2, 2, 1)  # no model call
    c.score("other query", ["aa"])  # same text, different query: a miss
    assert (c.hits, c.misses, _LengthScorer.calls) == (2, 3, 2)
    assert c.score("q", []) == []
    assert c.name == "len"
    assert list(tmp_path.glob("*.sqlite")), "one sqlite file per model"


def test_registry_and_config_validation(tmp_path: Path) -> None:
    assert "bge-reranker-v2-m3" in rr.RERANKERS  # CLAUDE.md stack
    assert isinstance(get_reranker("bge-reranker-v2-m3"), CachedReranker)
    assert get_reranker("bge-reranker-v2-m3", cache=False).name == "bge-reranker-v2-m3"
    with pytest.raises(ValueError):
        get_reranker("no-such-model")
    cfg = load_config(Path("evals/configs/hybrid-bm25-rerank-local.yaml"))
    assert cfg.rerank == "bge-reranker-v2-m3" and cfg.candidates == 20
    assert _fmt_retrieval(cfg) == "hybrid/bm25 + bge-reranker-v2-m3"
    assert _fmt_retrieval(load_config(Path("evals/configs/dense-rerank-local.yaml"))) == (
        "dense + bge-reranker-v2-m3"
    )
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nrerank: cohere-rerank-3\n")
    with pytest.raises(ValueError, match="rerank"):
        load_config(bad)


def test_cross_encoder_without_fastembed_fails_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake(name: str, *a: object, **k: object) -> object:
        if name.startswith("fastembed"):
            raise ImportError(name)
        return real_import(name, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(RuntimeError, match="uv sync --extra local"):
        rr.CrossEncoder("BAAI/bge-reranker-v2-m3").score("q", ["t"])
    assert rr.CrossEncoder("BAAI/x").score("q", []) == []  # no model needed for nothing


def test_factory_wraps_first_stage_in_reranker(
    pg: psycopg.Connection, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    index_corpus(RunConfig(name="t", embedding="hash64"), pg, HashEmbedder(), FIXTURES)
    monkeypatch.setitem(rr.RERANKERS, "len", _LengthScorer)
    monkeypatch.setattr(rr, "CACHE_DIR", tmp_path)  # keep the test's score cache out of .cache/
    for kind in ("dense", "sparse", "hybrid"):
        cfg = RunConfig(name="t", embedding="hash64", retrieval=kind, rerank="len", candidates=8)
        r = build_retriever(cfg, pg)
        assert isinstance(r, RerankedRetriever) and r.name.startswith("rerank(len over 8; " + kind)
        hits = r.search("lock table", top_k=3)
        assert 0 < len(hits) <= 3
        assert [len(h.text) for h in hits] == sorted((len(h.text) for h in hits), reverse=True)
