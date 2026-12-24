"""Run configs: one YAML per variant (CLAUDE.md rule 4).

    name: baseline
    chunking: fixed512              # key in ingest.chunk.STRATEGIES
    embedding: text-embedding-3-small   # key in ingest.embed.EMBEDDERS
    retrieval: dense                # dense | sparse | hybrid
    top_k: 5
    sparse_scoring: ts_rank_cd      # sparse/hybrid only: ts_rank_cd | bm25
    candidates: 20                  # hybrid: hits from each side before fusion; rerank: pool size
    rrf_k: 60                       # hybrid only: reciprocal-rank-fusion constant
    rerank: null                    # key in retrieval.rerank.RERANKERS, or null
    generation: claude-opus-5-5     # answer model, used only with run.py --generate
    prompt: v1                      # key in generation.prompts.PROMPTS
    judge: claude-sonnet-4-6        # faithfulness judge, used only with --faithfulness

Unknown keys are an error so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from ingest.chunk import STRATEGIES
from ingest.embed import EMBEDDERS

RETRIEVALS = ("dense", "sparse", "hybrid")


@dataclass(frozen=True)
class RunConfig:
    name: str
    chunking: str = "fixed512"
    embedding: str = "text-embedding-3-small"
    retrieval: str = "dense"
    top_k: int = 5
    sparse_scoring: str = "ts_rank_cd"
    candidates: int = 20
    rrf_k: int = 60
    rerank: str | None = None
    generation: str = "claude-opus-5-5"
    prompt: str = "v1"
    judge: str = "claude-sonnet-4-6"


def load_config(path: Path) -> RunConfig:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at top level")
    known = {f.name for f in fields(RunConfig)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"{path}: unknown keys {unknown}; allowed: {sorted(known)}")
    if "name" not in data:
        raise ValueError(f"{path}: 'name' is required")
    cfg = RunConfig(**data)
    if cfg.chunking not in STRATEGIES:
        raise ValueError(f"{path}: chunking {cfg.chunking!r} not in {sorted(STRATEGIES)}")
    if cfg.embedding not in EMBEDDERS:
        raise ValueError(f"{path}: embedding {cfg.embedding!r} not in {sorted(EMBEDDERS)}")
    if cfg.retrieval not in RETRIEVALS:
        raise ValueError(f"{path}: retrieval {cfg.retrieval!r} not in {RETRIEVALS}")
    if not isinstance(cfg.top_k, int) or cfg.top_k < 1:
        raise ValueError(f"{path}: top_k must be a positive integer")
    from retrieval.rerank import RERANKERS  # local imports: retrieval depends on evals.config
    from retrieval.sparse import SCORINGS

    if cfg.sparse_scoring not in SCORINGS:
        raise ValueError(f"{path}: sparse_scoring {cfg.sparse_scoring!r} not in {SCORINGS}")
    if cfg.rerank is not None and cfg.rerank not in RERANKERS:
        raise ValueError(f"{path}: rerank {cfg.rerank!r} not in {sorted(RERANKERS)}")
    if not isinstance(cfg.candidates, int) or cfg.candidates < 1:
        raise ValueError(f"{path}: candidates must be a positive integer")
    if not isinstance(cfg.rrf_k, int) or cfg.rrf_k < 0:
        raise ValueError(f"{path}: rrf_k must be a non-negative integer")
    from generation.prompts import PROMPTS  # local import: generation depends on retrieval

    if cfg.prompt not in PROMPTS:
        raise ValueError(f"{path}: prompt {cfg.prompt!r} not in {sorted(PROMPTS)}")
    if not isinstance(cfg.judge, str) or not cfg.judge:
        raise ValueError(f"{path}: judge must be a model name")
    return cfg
