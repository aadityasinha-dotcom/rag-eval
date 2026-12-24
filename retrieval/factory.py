"""Pick the retriever a config names: dense | sparse | hybrid, optionally wrapped in a reranker."""

from __future__ import annotations

import psycopg

from evals.config import RunConfig
from ingest.embed import get_embedder
from retrieval.base import Retriever
from retrieval.dense import DenseRetriever
from retrieval.hybrid import HybridRetriever
from retrieval.rerank import RerankedRetriever, get_reranker
from retrieval.sparse import SparseRetriever


def build_retriever(
    config: RunConfig, conn: psycopg.Connection, instrumented: bool = False
) -> Retriever:
    base = _first_stage(config, conn, instrumented)
    if config.rerank is None:
        return base
    return RerankedRetriever(base, get_reranker(config.rerank), config.candidates)


def _first_stage(config: RunConfig, conn: psycopg.Connection, instrumented: bool) -> Retriever:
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
