"""Reranking: a cross-encoder rescores the candidate pool a first-stage retriever
returns, and the top k by that score is the answer.

A bi-encoder (dense) embeds query and chunk separately and compares vectors; a
cross-encoder reads the query and the chunk together and emits one relevance
score. It is far more accurate and far too slow to run over 16k chunks, so it
only ever sees `candidates` hits from the stage below it. The baseline
analysis found the right page in the top 5 for most non-hits but the wrong
chunk of it; a wider pool plus a reader that sees query and chunk together is
the direct remedy for that.

Plain Python (CLAUDE.md rule 6): the model is a local ONNX cross-encoder via
fastembed (`uv sync --extra local`), no service, no key. Scores are cached in
sqlite keyed by (model, sha256(query), sha256(text)), so re-running an eval
over unchanged chunks costs nothing.

RERANKERS maps a config's `rerank:` value to a factory.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ingest.parse import CACHE_DIR
from retrieval.base import Hit, Retriever


class Reranker(Protocol):
    @property
    def name(self) -> str: ...

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """One relevance score per text, higher is better, model-specific scale."""
        ...


class CrossEncoder:
    """fastembed TextCrossEncoder; the model is loaded on first use."""

    def __init__(self, model: str, batch_size: int = 16, engine: Any | None = None) -> None:
        self._model = model
        self._batch = batch_size
        self._engine = engine

    @property
    def name(self) -> str:
        return self._model.split("/", 1)[-1]

    def _get_engine(self) -> Any:
        if self._engine is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
            except ImportError:
                raise RuntimeError(
                    f"fastembed is not installed; needed for the reranker {self.name}. "
                    "Run `uv sync --extra local`."
                ) from None
            self._engine = TextCrossEncoder(self._model)
        return self._engine

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        return [
            float(s) for s in self._get_engine().rerank(query, list(texts), batch_size=self._batch)
        ]


def _key(query: str, text: str) -> str:
    h = hashlib.sha256()
    h.update(query.encode("utf-8"))
    h.update(b"\x00")
    h.update(text.encode("utf-8"))
    return h.hexdigest()


@dataclass
class CachedReranker:
    """Wraps any Reranker with a sqlite cache keyed by (model, sha256(query || text))."""

    inner: Reranker
    cache_dir: Path = field(default_factory=lambda: CACHE_DIR / "rerank")
    hits: int = 0
    misses: int = 0

    @property
    def name(self) -> str:
        return self.inner.name

    def _db(self) -> sqlite3.Connection:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", self.inner.name)
        conn = sqlite3.connect(self.cache_dir / f"{safe}.sqlite")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, score REAL NOT NULL)"
        )
        return conn

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        keys = [_key(query, t) for t in texts]
        with self._db() as db:
            found: dict[str, float] = {}
            unique = list(dict.fromkeys(keys))
            for i in range(0, len(unique), 900):
                part = unique[i : i + 900]
                marks = ",".join("?" * len(part))
                for key, s in db.execute(
                    f"SELECT key, score FROM scores WHERE key IN ({marks})", part
                ):
                    found[key] = float(s)
            missing = [k for k in unique if k not in found]
            self.hits += len(unique) - len(missing)
            self.misses += len(missing)
            if missing:
                first_text = {k: t for k, t in zip(keys, texts, strict=True)}
                scores = self.inner.score(query, [first_text[k] for k in missing])
                if len(scores) != len(missing):
                    raise RuntimeError(
                        f"{self.name}: expected {len(missing)} scores, got {len(scores)}"
                    )
                for k, s in zip(missing, scores, strict=True):
                    found[k] = s
                db.executemany(
                    "INSERT OR REPLACE INTO scores (key, score) VALUES (?, ?)",
                    [(k, found[k]) for k in missing],
                )
        return [found[k] for k in keys]


class RerankedRetriever:
    """Ask `base` for `candidates` hits, rescore them with `reranker`, return the top k.
    Ties broken by the base's rank so the result is deterministic."""

    def __init__(self, base: Retriever, reranker: Reranker, candidates: int = 20) -> None:
        if candidates < 1:
            raise ValueError("candidates must be positive")
        self.base = base
        self.reranker = reranker
        self.candidates = candidates

    @property
    def name(self) -> str:
        return f"rerank({self.reranker.name} over {self.candidates}; {self.base.name})"

    def search(self, query: str, top_k: int) -> list[Hit]:
        pool = self.base.search(query, max(self.candidates, top_k))
        if not pool:
            return []
        scores = self.reranker.score(query, [h.text for h in pool])
        order = sorted(range(len(pool)), key=lambda i: (-scores[i], i))
        return [
            Hit(
                chunk_id=pool[i].chunk_id, doc_id=pool[i].doc_id, text=pool[i].text, score=scores[i]
            )
            for i in order[:top_k]
        ]


# --------------------------------------------------------------- registry

RERANKERS: dict[str, Callable[[], Reranker]] = {
    "bge-reranker-v2-m3": lambda: CrossEncoder("BAAI/bge-reranker-v2-m3"),
    "bge-reranker-v2-m3-int8": lambda: CrossEncoder("BAAI/bge-reranker-v2-m3-int8"),
    "ms-marco-MiniLM-L-6-v2": lambda: CrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2"),
}


def get_reranker(name: str, cache: bool = True) -> Reranker:
    if name not in RERANKERS:
        raise ValueError(f"unknown reranker {name!r}; known: {sorted(RERANKERS)}")
    inner = RERANKERS[name]()
    return CachedReranker(inner) if cache else inner
