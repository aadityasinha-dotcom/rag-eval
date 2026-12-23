"""Pick the retriever a config names. Reranking registers here in a later phase."""

from __future__ import annotations

import psycopg

from evals.config import RunConfig
from ingest.embed import get_embedder
from retrieval.base import Retriever
from retrieval.dense import DenseRetriever
from retrieval.hybrid import HybridRetriever
from retrieval.sparse import SparseRetriever


def build_retriever(
    config: RunConfig, conn: psycopg.Connection, instrumented: bool = False
) -> Retriever:
    if config.rerank is not None:
        raise NotImplementedError("reranking is a later phase (CLAUDE.md)")
    if config.retrieval == "sparse":
        return SparseRetriever(conn, config.chunking, config.sparse_scoring)
    embedder = get_embedder(config.embedding, instrumented=instrumented)
    dense = DenseRetriever(conn, embedder, config.chunking)
    if config.retrieval == "dense":
        return dense
    if config.retrieval == "hybrid":
        sparse = SparseRetriever(conn, config.chunking, config.sparse_scoring)
        return HybridRetriever(dense, sparse, config.candidates, config.rrf_k)
    raise NotImplementedError(f"retrieval={config.retrieval!r} is not implemented")
