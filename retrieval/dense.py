"""Dense retrieval: embed the query, cosine similarity against pgvector, top k.

Plain SQL on the tables ingest/index.py fills (CLAUDE.md rule 6). `<=>` is
pgvector's cosine distance; score = 1 - distance, so 1.0 is identical and
0.0 orthogonal. With no ANN index this is an exact scan, which is what the
baseline wants: recall numbers reflect the embedding, not an index's recall.

    python -m retrieval.search "how do I lock a table without waiting" \
        --config evals/configs/baseline.yaml
"""

from __future__ import annotations

from collections.abc import Sequence

import psycopg
from pgvector import Vector

from ingest.embed import Embedder
from retrieval.base import Hit

_SQL = """
SELECT c.chunk_id, c.doc_id, c.text, 1 - (e.embedding <=> %(q)s) AS score
  FROM embeddings e
  JOIN chunks c ON c.strategy = e.strategy AND c.chunk_id = e.chunk_id
 WHERE e.strategy = %(strategy)s AND e.model = %(model)s
 ORDER BY e.embedding <=> %(q)s, c.chunk_id
 LIMIT %(k)s
"""


def search_vector(
    conn: psycopg.Connection,
    query_vec: Sequence[float],
    strategy: str,
    model: str,
    top_k: int,
) -> list[Hit]:
    """Top-k by cosine similarity for an already-embedded query."""
    rows = conn.execute(
        _SQL,
        {"q": Vector(list(query_vec)), "strategy": strategy, "model": model, "k": top_k},
    ).fetchall()
    return [Hit(chunk_id=r[0], doc_id=r[1], text=r[2], score=float(r[3])) for r in rows]


class DenseRetriever:
    def __init__(self, conn: psycopg.Connection, embedder: Embedder, strategy: str) -> None:
        self.conn = conn
        self.embedder = embedder
        self.strategy = strategy

    @property
    def name(self) -> str:
        return f"dense({self.strategy}/{self.embedder.name})"

    def search(self, query: str, top_k: int) -> list[Hit]:
        (vec,) = self.embedder.embed([query])
        return search_vector(self.conn, vec, self.strategy, self.embedder.name, top_k)
