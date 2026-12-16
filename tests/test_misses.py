from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals import misses
from evals.run import run, write_run_file
from tests.test_run import CFG, ENTRIES, TABLE, ScriptedRetriever


def _run_file(tmp_path: Path) -> Path:
    res = run(CFG, ENTRIES, ScriptedRetriever(TABLE))
    return write_run_file(res, tmp_path)


def test_report_lists_partial_misses_worst_first_with_marks(tmp_path: Path) -> None:
    text = misses.report(misses.load_run(_run_file(tmp_path)))
    assert "q2 [multi-hop] recall=0.50" in text  # the only non-perfect scored query
    assert "q1 " not in text  # full hit hidden by default
    assert "wanted:    wal#c1 ✗, wal#c2 ✓" in text
    assert "retrieved: x#c0 (1.000), wal#c2 (0.900), z#c0 (0.800)" in text
    assert "Q: wal?" in text  # golden question carried in the run file
    assert "note: right page, wrong chunk(s)" in text
    assert "summary: 1 hit, 1 partial, 0 miss of 2 scored (1 unanswerable skipped)" in text
    assert "multi-hop   hit 0/1, partial 1, miss 0" in text
    assert "pages with missed chunks: wal (1)" in text


def test_all_and_limit(tmp_path: Path) -> None:
    run_data = misses.load_run(_run_file(tmp_path))
    full = misses.report(run_data, show_all=True)
    assert "q1 [single-hop] recall=1.00" in full and "q2 " in full
    assert "q3" not in full.split("summary")[0]  # unanswerable never listed as a miss
    limited = misses.report(run_data, show_all=True, limit=1)
    assert "q2 " in limited and "q1 [" not in limited  # worst first, then cut


def test_cli_defaults_to_newest_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(misses, "RUNS_DIR", tmp_path)
    assert misses.main([]) == 1
    assert "no run file" in capsys.readouterr().err
    p = _run_file(tmp_path)
    assert misses.main([]) == 0
    assert "summary:" in capsys.readouterr().out
    assert misses.main([str(p), "--limit", "1"]) == 0
    assert json.loads(p.read_text())["golden_questions"]["q1"] == "lock?"
