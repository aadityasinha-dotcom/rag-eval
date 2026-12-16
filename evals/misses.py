"""Read a run file and show where retrieval failed, so the next change is chosen
from evidence rather than from the build-order list.

    python -m evals.misses evals/runs/<config>-<utc>.json [--all] [--limit N]

Default: every scored query whose recall@k is below 1, worst first, with the
ids it should have found (hit/miss marked) and what came back instead. --all
also lists full hits. Ends with a summary by difficulty and the pages whose
chunks were missed most often.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "evals" / "runs"


def load_run(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def latest_run(runs_dir: Path | None = None) -> Path | None:
    files = sorted((runs_dir or RUNS_DIR).glob("*.json"))
    return files[-1] if files else None


def classify(q: dict[str, Any]) -> str:
    r = q["metrics"]["recall"]
    if r is None:
        return "unanswerable"
    if r >= 1.0:
        return "hit"
    return "partial" if r > 0 else "miss"


def report(run: dict[str, Any], show_all: bool = False, limit: int | None = None) -> str:
    k = run["config"]["top_k"]
    questions = {q["id"]: q for q in run["queries"]}
    golden_q = run.get("golden_questions", {})  # optional, newer run files
    scored = [q for q in run["queries"] if q["metrics"]["recall"] is not None]
    rows = scored if show_all else [q for q in scored if q["metrics"]["recall"] < 1.0]
    rows.sort(key=lambda q: (q["metrics"]["recall"], q["metrics"]["mrr"], q["id"]))
    if limit:
        rows = rows[:limit]

    out: list[str] = []
    out.append(
        f"# {run['config']['name']} ({run['retriever']}, k={k}) started {run['started_utc']} "
        f"commit {run.get('commit') or '-'}"
    )
    for q in rows:
        m = q["metrics"]
        found = set(q["retrieved"])
        out.append("")
        out.append(
            f"{q['id']} [{q['difficulty']}] recall={m['recall']:.2f} mrr={m['mrr']:.2f} "
            f"ndcg={m['ndcg']:.2f}"
        )
        if q["id"] in golden_q:
            out.append(f"  Q: {golden_q[q['id']]}")
        out.append(
            "  wanted:    "
            + ", ".join(f"{cid}{' ✓' if cid in found else ' ✗'}" for cid in q["relevant"])
        )
        got = ", ".join(
            f"{cid} ({s:.3f})" for cid, s in zip(q["retrieved"], q["scores"], strict=False)
        )
        out.append(f"  retrieved: {got or '(nothing)'}")
        wanted_docs = {cid.split("#")[0] for cid in q["relevant"]}
        got_docs = {cid.split("#")[0] for cid in q["retrieved"]}
        if wanted_docs & got_docs and m["recall"] < 1.0:
            out.append("  note: right page, wrong chunk(s)")
    out.append("")

    by_class = Counter(classify(q) for q in run["queries"])
    out.append(
        f"summary: {by_class['hit']} hit, {by_class['partial']} partial, {by_class['miss']} miss "
        f"of {len(scored)} scored ({by_class['unanswerable']} unanswerable skipped)"
    )
    by_diff: dict[str, Counter[str]] = {}
    for q in run["queries"]:
        by_diff.setdefault(q["difficulty"], Counter())[classify(q)] += 1
    for d, c in sorted(by_diff.items()):
        if d == "unanswerable":
            continue
        n = sum(c.values())
        out.append(f"  {d:11s} hit {c['hit']}/{n}, partial {c['partial']}, miss {c['miss']}")
    missed_pages = Counter(
        cid.split("#")[0] for q in scored for cid in q["relevant"] if cid not in set(q["retrieved"])
    )
    if missed_pages:
        out.append(
            "pages with missed chunks: "
            + ", ".join(f"{p} ({n})" for p, n in missed_pages.most_common(8))
        )
    _ = questions
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.misses", description=__doc__.splitlines()[0])
    ap.add_argument("run", nargs="?", type=Path, help="run file; default: newest in evals/runs/")
    ap.add_argument("--all", action="store_true", help="include full hits")
    ap.add_argument("--limit", type=int, default=None, help="show at most N queries")
    args = ap.parse_args(argv)
    path = args.run or latest_run()
    if path is None or not path.is_file():
        print("no run file found; run `make eval CONFIG=...` first", file=sys.stderr)
        return 1
    print(report(load_run(path), show_all=args.all, limit=args.limit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
