"""evals/relabel.py: span projection, proposal and apply, on synthetic documents."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals import relabel
from evals.golden import GoldenEntry, load_golden, validate
from ingest.chunk import Chunk, FixedSizeStrategy, SectionStrategy


def _chunks(doc: str, strategy: FixedSizeStrategy | SectionStrategy, text: str) -> list[Chunk]:
    from ingest.parse import ParsedDoc

    return strategy.chunk(ParsedDoc(doc_id=doc, path=Path(f"{doc}.txt"), text=text))


def test_merge_spans_and_candidates_overlap_fractions() -> None:
    assert relabel.merge_spans([(10, 20), (0, 12), (30, 40)]) == [(0, 20), (30, 40)]
    text = "Alpha paragraph one.\n\nBeta paragraph two is here.\n\nGamma three.\n\nDelta four."
    old = _chunks("d", FixedSizeStrategy("fixed512", size=30, overlap=5), text)
    new = _chunks("d", SectionStrategy("s", max_chars=30), text)
    # new: c0 [0:22) Alpha, c1 [22:51) Beta, c2 [51:76) Gamma+Delta
    assert [(c.start, c.end) for c in new] == [(0, 22), (22, 51), (51, 76)]
    cited = [old[1]]  # [25:55): "a paragraph two is here.\n\nGamm"
    cands = relabel.candidates_for(cited, new, answer="Beta paragraph two is here")
    assert [c.id for c in cands] == ["d#c1", "d#c2"]  # Alpha ends before the cited span
    beta, gamma = cands
    assert beta.frac_new == pytest.approx(26 / 29, abs=1e-3) and beta.answer_overlap > 0.5
    assert beta.frac_old == pytest.approx(26 / 30, abs=1e-3)
    assert gamma.frac_new == pytest.approx(4 / 25, abs=1e-3) and gamma.answer_overlap < 0.2


def test_propose_report_and_apply_roundtrip(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "d.txt").write_text(
        "Alpha paragraph one.\n\nBeta paragraph two is here.\n\nGamma three.\n\nDelta four."
    )
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        json.dumps(
            {
                "id": "q001",
                "question": "where is beta?",
                "answer": "Beta paragraph two is here.",
                "relevant_chunk_ids": ["d#c1"],
                "difficulty": "single-hop",
            }
        )
        + "\n"
        + json.dumps(
            {
                "id": "q002",
                "question": "nothing",
                "answer": "Not answerable from the documentation.",
                "relevant_chunk_ids": [],
                "difficulty": "unanswerable",
            }
        )
        + "\n"
    )
    src = FixedSizeStrategy("fixed512", size=30, overlap=5)
    tgt = SectionStrategy("s", max_chars=30)
    entries = load_golden(golden)
    prop = relabel.propose(entries, src, tgt, corpus, threshold=0.5)
    assert set(prop["entries"]) == {"q001"}  # unanswerable entries need no labels
    p = prop["entries"]["q001"]
    assert p["old"] == ["d#c1"] and p["selected"] == ["d#c1"]  # beta mostly inside the cited span
    text = relabel.report(prop)
    assert "## q001" in text and "* d#c1" in text and "Beta paragraph two" in text

    target_ids = {c.chunk_id for c in _chunks("d", tgt, (corpus / "d.txt").read_text())}
    # a bad selection is refused and nothing is written
    bad = json.loads(json.dumps(prop))
    bad["entries"]["q001"]["selected"] = ["d#c99"]
    written, problems = relabel.apply(golden, bad, target_ids)
    assert written == 0 and problems and "d#c99" in problems[0]
    assert "relevant_chunk_ids_by_strategy" not in golden.read_text()
    # the reviewed selection is written under the target strategy only
    written, problems = relabel.apply(golden, prop, target_ids)
    assert (written, problems) == (1, [])
    after = load_golden(golden)
    assert after[0].relevant_chunk_ids == ("d#c1",)  # base labels untouched
    assert after[0].relevant_for("s") == ("d#c1",)
    assert after[1].relevant_for("s") == ()
    assert validate(after, target_ids, "s") == []
    with pytest.raises(ValueError, match="not labelled"):
        after[0].relevant_for("other")
    assert (
        validate(after, target_ids, "other")
        and "not labelled" in validate(after, target_ids, "other")[0]
    )


def test_apply_refuses_base_strategy_and_missing_entries(tmp_path: Path) -> None:
    golden = tmp_path / "g.jsonl"
    golden.write_text(
        json.dumps(
            {
                "id": "q001",
                "question": "?",
                "answer": "a",
                "relevant_chunk_ids": ["d#c0"],
                "difficulty": "single-hop",
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError):
        relabel.apply(golden, {"to": "fixed512", "entries": {}}, {"d#c0"})
    written, problems = relabel.apply(golden, {"to": "s", "entries": {}}, {"d#c0"})
    assert written == 0 and "not in proposal" in problems[0]


def test_golden_entry_strategies_and_lock_paths() -> None:
    from evals.golden import lock_path_for

    e = GoldenEntry("q", "?", "a", ("d#c0",), "single-hop", {"s": ("d#c3",)})
    assert e.strategies() == ("fixed512", "s") and e.relevant_for("fixed512") == ("d#c0",)
    g = Path("evals/golden.jsonl")
    assert lock_path_for(g).name == "golden.lock.json"
    assert lock_path_for(g, "sections512").name == "golden.sections512.lock.json"
