"""Hybrid retrieval: dense and sparse candidate lists fused by reciprocal rank.

Reciprocal rank fusion (Cormack et al. 2009): each list contributes
1 / (rrf_k + rank) for every chunk it holds, ranks starting at 1, and chunks
are ordered by the sum. It needs no score calibration between cosine
similarity and ts_rank_cd, which are on unrelated scales, and rrf_k=60 is the
paper's constant. Each side returns `candidates` hits (more than top_k), so a
chunk ranked 7th by both sides can still make a top-5 that neither side alone
would give it.

Pure Python over two Hit lists; the SQL stays in dense.py and sparse.py.
"""

from __future__ import annotations

from collections.abc import Sequence

from retrieval.base import Hit, Retriever


def rrf(lists: Sequence[Sequence[Hit]], k: int = 60) -> list[Hit]:
    """Fuse ranked lists; score is the RRF sum, ties broken by chunk_id."""
    if k < 0:
        raise ValueError("rrf k must be non-negative")
    scores: dict[str, float] = {}
    seen: dict[str, Hit] = {}
    for hits in lists:
        for rank, h in enumerate(hits, start=1):
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + 1.0 / (k + rank)
            seen.setdefault(h.chunk_id, h)
    order = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [
        Hit(chunk_id=cid, doc_id=seen[cid].doc_id, text=seen[cid].text, score=scores[cid])
        for cid in order
    ]


class HybridRetriever:
    def __init__(
        self, dense: Retriever, sparse: Retriever, candidates: int = 20, rrf_k: int = 60
    ) -> None:
        if candidates < 1:
            raise ValueError("candidates must be positive")
        self.dense = dense
        self.sparse = sparse
        self.candidates = candidates
        self.rrf_k = rrf_k

    @property
    def name(self) -> str:
        return (
            f"hybrid(rrf k={self.rrf_k}, {self.candidates} each; "
            f"{self.dense.name} + {self.sparse.name})"
        )

    def search(self, query: str, top_k: int) -> list[Hit]:
        n = max(self.candidates, top_k)
        fused = rrf([self.dense.search(query, n), self.sparse.search(query, n)], self.rrf_k)
        return fused[:top_k]
