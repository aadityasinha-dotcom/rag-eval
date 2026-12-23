"""retrieval/sparse.py and retrieval/hybrid.py: offline RRF checks plus Postgres-backed
checks (fixture `pg`: skipped without a database, required in CI)."""

from __future__ import annotations

from pathlib import Path

import psycopg
import pytest

from evals.config import RunConfig, load_config
from ingest.embed import HashEmbedder
from ingest.index import index_corpus
from retrieval.base import Hit
from retrieval.dense import DenseRetriever
from retrieval.factory import build_retriever
from retrieval.hybrid import HybridRetriever, rrf
from retrieval.sparse import SparseRetriever, search_text

FIXTURES = Path(__file__).parent / "fixtures" / "corpus"
CONFIG = RunConfig(name="t", chunking="fixed512", embedding="hash64")


def _hit(cid: str, score: float = 0.0) -> Hit:
    return Hit(chunk_id=cid, doc_id=cid.split("#")[0], score=score, text=cid)


# --- RRF, hand-computed -----------------------------------------------------


def test_rrf_sums_reciprocal_ranks() -> None:
    a = [_hit("d#c1"), _hit("d#c2"), _hit("d#c3")]
    b = [_hit("d#c2"), _hit("d#c9")]
    fused = rrf([a, b], k=60)
    assert [h.chunk_id for h in fused] == ["d#c2", "d#c1", "d#c9", "d#c3"]
    # c2: rank 2 in a, rank 1 in b
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)  # c1: rank 1 in a only
    assert fused[2].score == pytest.approx(1 / 62)  # c9: rank 2 in b only
    assert fused[3].score == pytest.approx(1 / 63)


def test_rrf_ties_break_on_chunk_id_and_k_zero_allowed() -> None:
    fused = rrf([[_hit("z#c0")], [_hit("a#c0")]], k=0)
    assert [h.chunk_id for h in fused] == ["a#c0", "z#c0"]
    assert fused[0].score == fused[1].score == pytest.approx(1.0)
    assert rrf([[], []]) == []
    with pytest.raises(ValueError):
        rrf([[]], k=-1)


class _Fixed:
    """A retriever returning a canned list, for fusing without a database."""

    def __init__(self, name: str, hits: list[Hit]) -> None:
        self._name, self._hits = name, hits
        self.calls: list[tuple[str, int]] = []

    @property
    def name(self) -> str:
        return self._name

    def search(self, query: str, top_k: int) -> list[Hit]:
        self.calls.append((query, top_k))
        return self._hits[:top_k]


def test_hybrid_asks_each_side_for_candidates_then_truncates() -> None:
    dense = _Fixed("dense", [_hit(f"d#c{i}") for i in range(30)])
    sparse = _Fixed("sparse", [_hit("s#c0"), _hit("d#c5")])
    hy = HybridRetriever(dense, sparse, candidates=20, rrf_k=60)
    out = hy.search("q", top_k=3)
    assert dense.calls == [("q", 20)] and sparse.calls == [("q", 20)]
    assert len(out) == 3
    # d#c5 is in both lists (ranks 6 and 2): 1/66 + 1/62 beats d#c0's 1/61 alone.
    assert out[0].chunk_id == "d#c5"
    assert out[1].chunk_id in {"d#c0", "s#c0"}
    assert "dense" in hy.name and "sparse" in hy.name and "k=60" in hy.name
    # candidates never below top_k
    assert len(HybridRetriever(dense, sparse, candidates=1).search("q", top_k=4)) == 4
    with pytest.raises(ValueError):
        HybridRetriever(dense, sparse, candidates=0)


# --- Postgres ---------------------------------------------------------------


@pytest.fixture
def indexed(pg: psycopg.Connection) -> tuple[psycopg.Connection, HashEmbedder]:
    emb = HashEmbedder()
    index_corpus(CONFIG, pg, emb, FIXTURES)
    return pg, emb


def test_sparse_exact_text_ranks_first_and_or_semantics(
    indexed: tuple[psycopg.Connection, HashEmbedder],
) -> None:
    conn, _ = indexed
    text = conn.execute("SELECT text FROM chunks WHERE chunk_id = 'sql-lock#c0'").fetchone()[0]
    r = SparseRetriever(conn, "fixed512")
    hits = r.search(text, top_k=3)
    assert hits and hits[0].chunk_id == "sql-lock#c0"
    assert all(hits[i].score >= hits[i + 1].score for i in range(len(hits) - 1))
    assert all(isinstance(h, Hit) and h.doc_id == h.chunk_id.split("#")[0] for h in hits)
    # OR semantics: a nonsense term alongside a real one still finds the real one.
    assert search_text(conn, "qzxvbnmlk LOCK TABLE", "fixed512", 5)
    # nothing but stop words / unknown terms -> empty, no exception
    assert search_text(conn, "qzxvbnmlk", "fixed512", 5) == []
    assert search_text(conn, "the of and", "fixed512", 5) == []
    assert search_text(conn, "   ", "fixed512", 5) == []
    assert search_text(conn, "lock", "no-such-strategy", 5) == []
    assert r.name == "sparse(fixed512/ts_rank_cd)"


def test_sparse_is_case_insensitive_and_stemmed(
    indexed: tuple[psycopg.Connection, HashEmbedder],
) -> None:
    conn, _ = indexed
    lower = {h.chunk_id for h in search_text(conn, "locking tables", "fixed512", 10)}
    upper = {h.chunk_id for h in search_text(conn, "LOCK TABLE", "fixed512", 10)}
    assert lower and lower == upper


def test_hybrid_over_postgres_contains_both_sides(
    indexed: tuple[psycopg.Connection, HashEmbedder],
) -> None:
    conn, emb = indexed
    dense = DenseRetriever(conn, emb, "fixed512")
    sparse = SparseRetriever(conn, "fixed512")
    hy = HybridRetriever(dense, sparse, candidates=10)
    q = "lock table"
    fused = hy.search(q, top_k=5)
    assert 0 < len(fused) <= 5
    union = {h.chunk_id for h in dense.search(q, 10)} | {h.chunk_id for h in sparse.search(q, 10)}
    assert {h.chunk_id for h in fused} <= union
    assert fused[0].score >= fused[-1].score


def test_factory_builds_each_retrieval(indexed: tuple[psycopg.Connection, HashEmbedder]) -> None:
    conn, _ = indexed
    for kind, prefix in (("dense", "dense("), ("sparse", "sparse("), ("hybrid", "hybrid(")):
        cfg = RunConfig(name="t", embedding="hash64", retrieval=kind)
        assert build_retriever(cfg, conn).name.startswith(prefix)


def test_search_cli_without_database_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from retrieval import search

    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@127.0.0.1:1/nope")
    rc = search.main(["lock a table", "--config", "evals/configs/hybrid-local.yaml"])
    assert rc == 1 and "error:" in capsys.readouterr().err


def test_configs_load_and_validate_hybrid_knobs(tmp_path: Path) -> None:
    sparse = load_config(Path("evals/configs/sparse-local.yaml"))
    hybrid = load_config(Path("evals/configs/hybrid-local.yaml"))
    assert (sparse.retrieval, hybrid.retrieval) == ("sparse", "hybrid")
    assert (hybrid.candidates, hybrid.rrf_k) == (20, 60)
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\ncandidates: 0\n")
    with pytest.raises(ValueError, match="candidates"):
        load_config(bad)
    bad.write_text("name: x\nrrf_k: -1\n")
    with pytest.raises(ValueError, match="rrf_k"):
        load_config(bad)


# --- BM25 -------------------------------------------------------------------


def test_bm25_stats_are_built_and_idempotent(
    indexed: tuple[psycopg.Connection, HashEmbedder],
) -> None:
    conn, _ = indexed
    n, avg = conn.execute(
        "SELECT n_chunks, avg_len FROM strategy_stats WHERE strategy = 'fixed512'"
    ).fetchone()
    assert n == conn.execute("SELECT count(*) FROM chunks WHERE strategy='fixed512'").fetchone()[0]
    assert avg > 0
    # df for a lexeme equals the number of chunks whose tsv holds it
    lex, df = conn.execute(
        "SELECT lexeme, df FROM lexeme_df WHERE strategy='fixed512' "
        "ORDER BY df DESC, lexeme LIMIT 1"
    ).fetchone()
    direct = conn.execute(
        "SELECT count(*) FROM chunks WHERE strategy='fixed512' AND tsv @@ to_tsquery(%s)", (lex,)
    ).fetchone()[0]
    assert df == direct
    before = conn.execute("SELECT count(*) FROM lexeme_df").fetchone()[0]
    index_corpus(CONFIG, conn, HashEmbedder(), FIXTURES)  # second run: same stats, no duplicates
    assert conn.execute("SELECT count(*) FROM lexeme_df").fetchone()[0] == before


def test_bm25_single_term_matches_hand_formula(
    indexed: tuple[psycopg.Connection, HashEmbedder],
) -> None:
    from retrieval.sparse import bm25_term

    conn, _ = indexed
    n, avg = conn.execute(
        "SELECT n_chunks, avg_len FROM strategy_stats WHERE strategy='fixed512'"
    ).fetchone()
    hits = search_text(conn, "nowait", "fixed512", 10, scoring="bm25")
    assert hits, "fixture sql-lock.html mentions NOWAIT"
    df = conn.execute(
        "SELECT df FROM lexeme_df WHERE strategy='fixed512' AND lexeme='nowait'"
    ).fetchone()[0]
    assert len(hits) == df  # every chunk holding the term, and only those
    for h in hits:
        tf, length = conn.execute(
            """SELECT coalesce(array_length(u.positions, 1), 1), length(c.tsv)
                 FROM chunks c, LATERAL unnest(c.tsv) u
                WHERE c.strategy='fixed512' AND c.chunk_id=%s AND u.lexeme='nowait'""",
            (h.chunk_id,),
        ).fetchone()
        assert h.score == pytest.approx(bm25_term(tf, df, n, length, avg), rel=1e-6)
    assert all(hits[i].score >= hits[i + 1].score for i in range(len(hits) - 1))


def test_bm25_weights_rare_terms_over_common_ones(
    indexed: tuple[psycopg.Connection, HashEmbedder],
) -> None:
    conn, _ = indexed
    # "table" is in most chunks of the fixture corpus; "nowait" in very few. A query with
    # both must put a NOWAIT chunk first under BM25, while ts_rank_cd has no IDF to do so.
    bm = search_text(conn, "table nowait", "fixed512", 3, scoring="bm25")
    assert bm and "nowait" in bm[0].text.lower()
    assert SparseRetriever(conn, "fixed512", "bm25").name == "sparse(fixed512/bm25)"
    assert search_text(conn, "qzxvbnmlk", "fixed512", 5, scoring="bm25") == []
    with pytest.raises(ValueError):
        search_text(conn, "x", "fixed512", 5, scoring="tfidf")
    with pytest.raises(ValueError):
        SparseRetriever(conn, "fixed512", "tfidf")


def test_bm25_configs_load_and_label_rows(tmp_path: Path) -> None:
    from evals.run import _fmt_retrieval

    cfg = load_config(Path("evals/configs/hybrid-bm25-local.yaml"))
    assert (cfg.retrieval, cfg.sparse_scoring) == ("hybrid", "bm25")
    assert _fmt_retrieval(cfg) == "hybrid/bm25"
    assert _fmt_retrieval(load_config(Path("evals/configs/sparse-local.yaml"))) == "sparse"
    assert _fmt_retrieval(load_config(Path("evals/configs/baseline-local.yaml"))) == "dense"
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nsparse_scoring: tfidf\n")
    with pytest.raises(ValueError, match="sparse_scoring"):
        load_config(bad)
