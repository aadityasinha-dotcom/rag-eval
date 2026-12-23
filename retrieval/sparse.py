"""Sparse retrieval: Postgres full-text search over the generated tsvector column.

Plain SQL on `chunks.tsv` (CLAUDE.md rule 6). The query goes through
`plainto_tsquery('english', ...)`, which stems, drops stop words and ANDs the
terms; the `&` are then rewritten to `|` so a question only has to share
*some* terms with a chunk. AND semantics return nothing for most natural
questions ("how many clients can connect at once" has to match every word).

Two scorers, chosen by the config's `sparse_scoring`:

- `ts_rank_cd`: Postgres' cover-density rank. No inverse document frequency,
  so `pg_trgm` and `table` weigh the same. The first sparse row used this.
- `bm25`: Okapi BM25 (k1=1.2, b=0.75) computed in SQL from the statistics
  ingest/index.py maintains in `lexeme_df` / `strategy_stats`. Term frequency
  is the lexeme's position count in the chunk; document length is the
  chunk's distinct-lexeme count (what `length(tsvector)` gives), and the mean
  length is over the same measure, so the normalisation is self-consistent.

    python -m retrieval.search "pg_trgm similarity" --config evals/configs/sparse-bm25-local.yaml
"""

from __future__ import annotations

import math

import psycopg

from retrieval.base import Hit

SCORINGS = ("ts_rank_cd", "bm25")
BM25_K1 = 1.2
BM25_B = 0.75

# Ties broken by chunk_id for determinism in both queries.
_TSRANK_SQL = """
WITH q AS (
    SELECT replace(plainto_tsquery('english', %(q)s)::text, '&', '|')::tsquery AS tsq
)
SELECT c.chunk_id, c.doc_id, c.text, ts_rank_cd(c.tsv, q.tsq) AS score
  FROM chunks c, q
 WHERE c.strategy = %(strategy)s AND c.tsv @@ q.tsq
 ORDER BY score DESC, c.chunk_id
 LIMIT %(k)s
"""

_BM25_SQL = """
WITH q AS (
    SELECT replace(plainto_tsquery('english', %(q)s)::text, '&', '|')::tsquery AS tsq,
           tsvector_to_array(to_tsvector('english', %(q)s)) AS lex
), st AS (
    SELECT n_chunks, greatest(avg_len, 1) AS avg_len
      FROM strategy_stats WHERE strategy = %(strategy)s
), cand AS (
    SELECT c.chunk_id, c.doc_id, c.text, c.tsv, length(c.tsv) AS len
      FROM chunks c, q
     WHERE c.strategy = %(strategy)s AND c.tsv @@ q.tsq
), terms AS (
    SELECT cand.chunk_id, u.lexeme, coalesce(array_length(u.positions, 1), 1) AS tf, cand.len
      FROM cand, q, LATERAL unnest(cand.tsv) AS u
     WHERE u.lexeme = ANY (q.lex)
), scored AS (
    SELECT t.chunk_id,
           sum(ln(1 + (st.n_chunks - d.df + 0.5) / (d.df + 0.5))
               * t.tf * (%(k1)s + 1)
               / (t.tf + %(k1)s * (1 - %(b)s + %(b)s * t.len / st.avg_len))) AS score
      FROM terms t
      JOIN lexeme_df d ON d.strategy = %(strategy)s AND d.lexeme = t.lexeme, st
     GROUP BY t.chunk_id
)
SELECT cand.chunk_id, cand.doc_id, cand.text, scored.score
  FROM scored JOIN cand USING (chunk_id)
 ORDER BY score DESC, chunk_id
 LIMIT %(k)s
"""


def bm25_term(tf: int, df: int, n_chunks: int, length: int, avg_len: float) -> float:
    """One term's BM25 contribution, the formula _BM25_SQL implements (for tests)."""
    idf = math.log(1 + (n_chunks - df + 0.5) / (df + 0.5))
    return idf * tf * (BM25_K1 + 1) / (tf + BM25_K1 * (1 - BM25_B + BM25_B * length / avg_len))


def search_text(
    conn: psycopg.Connection, query: str, strategy: str, top_k: int, scoring: str = "ts_rank_cd"
) -> list[Hit]:
    """Top-k chunks sharing stemmed, non-stop-word terms with the query."""
    if scoring not in SCORINGS:
        raise ValueError(f"sparse_scoring {scoring!r} not in {SCORINGS}")
    if not query.strip():
        return []
    params = {"q": query, "strategy": strategy, "k": top_k, "k1": BM25_K1, "b": BM25_B}
    rows = conn.execute(_BM25_SQL if scoring == "bm25" else _TSRANK_SQL, params).fetchall()
    return [Hit(chunk_id=r[0], doc_id=r[1], text=r[2], score=float(r[3])) for r in rows]


class SparseRetriever:
    def __init__(
        self, conn: psycopg.Connection, strategy: str, scoring: str = "ts_rank_cd"
    ) -> None:
        if scoring not in SCORINGS:
            raise ValueError(f"sparse_scoring {scoring!r} not in {SCORINGS}")
        self.conn = conn
        self.strategy = strategy
        self.scoring = scoring

    @property
    def name(self) -> str:
        return f"sparse({self.strategy}/{self.scoring})"

    def search(self, query: str, top_k: int) -> list[Hit]:
        return search_text(self.conn, query, self.strategy, top_k, self.scoring)
