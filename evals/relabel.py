"""Re-label the golden set for another chunking strategy (CLAUDE.md rule 7).

Labels are chunk ids, and ids are positional per strategy, so a new strategy
needs its own list per entry. This tool does not decide those lists; it
narrows the reading. For every entry it projects the cited chunks' character
spans under the source strategy onto the target strategy's chunks, prints
each overlapping candidate with its text, and writes a proposal file whose
default selection is every candidate that mostly lies inside the cited text.
The labeller reads the candidates, edits `selected`, and applies the file.

    python -m evals.relabel --to sections512 --propose proposal.json   # report + proposal
    python -m evals.relabel --to sections512 --apply proposal.json     # write labels
    python -m evals.golden --freeze --strategy sections512             # then lock them

--apply rewrites evals/golden.jsonl in place, adding (or replacing) the target
strategy's list under `relevant_chunk_ids_by_strategy` and touching nothing
else. Unanswerable entries have no labels under any strategy.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evals.golden import BASE_STRATEGY, BY_STRATEGY_FIELD, DEFAULT_GOLDEN, GoldenEntry, load_golden
from ingest.chunk import STRATEGIES, Chunk, ChunkStrategy, chunk_corpus
from ingest.parse import DEFAULT_CORPUS, load_corpus

_WORD = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class Candidate:
    id: str
    start: int
    end: int
    frac_new: float  # share of the candidate's text that lies inside the cited spans
    frac_old: float  # largest share of any cited chunk that the candidate covers
    answer_overlap: float  # Jaccard of word sets, reference answer vs candidate text
    text: str


def merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def _jaccard(a: str, b: str) -> float:
    wa, wb = set(_WORD.findall(a.lower())), set(_WORD.findall(b.lower()))
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def candidates_for(cited: list[Chunk], target_chunks: list[Chunk], answer: str) -> list[Candidate]:
    """Target chunks (same doc) overlapping the union of the cited chunks' spans."""
    merged = merge_spans([(c.start, c.end) for c in cited])
    out: list[Candidate] = []
    for t in target_chunks:
        span = (t.start, t.end)
        inside = sum(_overlap(span, m) for m in merged)
        if inside == 0:
            continue
        frac_old = max(_overlap(span, (c.start, c.end)) / (c.end - c.start) for c in cited)
        out.append(
            Candidate(
                id=t.chunk_id,
                start=t.start,
                end=t.end,
                frac_new=round(inside / max(1, t.end - t.start), 3),
                frac_old=round(frac_old, 3),
                answer_overlap=round(_jaccard(answer, t.text), 3),
                text=t.text,
            )
        )
    return out


def propose(
    entries: list[GoldenEntry],
    source: ChunkStrategy,
    target: ChunkStrategy,
    corpus: Path,
    threshold: float = 0.5,
) -> dict[str, Any]:
    docs = load_corpus(corpus)
    src = {c.chunk_id: c for c in chunk_corpus(docs, source)}
    tgt_by_doc: dict[str, list[Chunk]] = {}
    for c in chunk_corpus(docs, target):
        tgt_by_doc.setdefault(c.doc_id, []).append(c)
    proposal: dict[str, Any] = {"from": source.name, "to": target.name, "entries": {}}
    for e in entries:
        if e.difficulty == "unanswerable":
            continue
        old = e.relevant_for(source.name)
        by_doc: dict[str, list[Chunk]] = {}
        for cid in old:
            if cid not in src:
                raise ValueError(f"{e.id}: {cid} does not exist under {source.name}")
            by_doc.setdefault(src[cid].doc_id, []).append(src[cid])
        cands: list[Candidate] = []
        for doc_id, cited in by_doc.items():
            cands.extend(candidates_for(cited, tgt_by_doc.get(doc_id, []), e.answer))
        selected = [c.id for c in cands if c.frac_new >= threshold or c.frac_old >= threshold]
        proposal["entries"][e.id] = {
            "question": e.question,
            "answer": e.answer,
            "old": list(old),
            "candidates": [asdict(c) for c in cands],
            "selected": selected,
        }
    return proposal


def report(proposal: dict[str, Any], full_text: bool = True) -> str:
    lines = [f"# relabel {proposal['from']} -> {proposal['to']}"]
    for qid, p in proposal["entries"].items():
        lines.append(
            f"\n## {qid}\nQ: {p['question']}\nA: {p['answer']}\nold: {', '.join(p['old'])}"
        )
        for c in p["candidates"]:
            mark = "*" if c["id"] in p["selected"] else " "
            lines.append(
                f" {mark} {c['id']}  [{c['start']}:{c['end']})  in-cited {c['frac_new']:.0%}  "
                f"covers-old {c['frac_old']:.0%}  answer-words {c['answer_overlap']:.2f}"
            )
            if full_text:
                body = " ".join(c["text"].split())
                lines.append(f"      {body}")
        lines.append(f"selected: {', '.join(p['selected']) or '(none)'}")
    return "\n".join(lines)


def apply(golden: Path, proposal: dict[str, Any], target_ids: set[str]) -> tuple[int, list[str]]:
    """Write each entry's `selected` list into the golden file under the target strategy.
    Returns (entries written, problems). Nothing is written if there are problems."""
    target = proposal["to"]
    if target == BASE_STRATEGY:
        raise ValueError(f"cannot relabel the base strategy {BASE_STRATEGY!r} this way")
    problems: list[str] = []
    selections: dict[str, list[str]] = {}
    for qid, p in proposal["entries"].items():
        sel = p.get("selected", [])
        if not sel:
            problems.append(f"{qid}: nothing selected")
        if len(set(sel)) != len(sel):
            problems.append(f"{qid}: repeated id in selection")
        for cid in sel:
            if cid not in target_ids:
                problems.append(f"{qid}: {cid} does not exist under {target}")
        selections[qid] = list(sel)
    if problems:
        return 0, problems
    out_lines: list[str] = []
    written = 0
    for raw in golden.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            out_lines.append(raw)
            continue
        obj = json.loads(raw)
        if obj["id"] in selections:
            by = dict(obj.get(BY_STRATEGY_FIELD, {}))
            by[target] = selections[obj["id"]]
            obj[BY_STRATEGY_FIELD] = by
            written += 1
        elif obj.get("difficulty") != "unanswerable" and obj["id"] not in selections:
            problems.append(f"{obj['id']}: in golden file but not in proposal")
        out_lines.append(json.dumps(obj, ensure_ascii=False))
    if problems:
        return 0, problems
    golden.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return written, []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m evals.relabel", description=__doc__.splitlines()[0]
    )
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--from", dest="source", choices=sorted(STRATEGIES), default=BASE_STRATEGY)
    ap.add_argument("--to", required=True, choices=sorted(STRATEGIES))
    ap.add_argument("--threshold", type=float, default=0.5, help="default-select overlap share")
    ap.add_argument("--ids-only", action="store_true", help="report without candidate texts")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--propose", type=Path, metavar="OUT.json")
    mode.add_argument("--apply", type=Path, metavar="PROPOSAL.json")
    args = ap.parse_args(argv)
    if args.source == args.to:
        print("error: --from and --to must differ", file=sys.stderr)
        return 1
    try:
        entries = load_golden(args.golden)
        if args.propose:
            prop = propose(
                entries, STRATEGIES[args.source], STRATEGIES[args.to], args.corpus, args.threshold
            )
            args.propose.write_text(
                json.dumps(prop, indent=1, ensure_ascii=False), encoding="utf-8"
            )
            print(report(prop, full_text=not args.ids_only))
            n = len(prop["entries"])
            print(f"\n# {n} entries, proposal written to {args.propose}", file=sys.stderr)
            return 0
        prop = json.loads(args.apply.read_text(encoding="utf-8"))
        if prop.get("to") != args.to:
            raise ValueError(f"proposal is for {prop.get('to')!r}, not {args.to!r}")
        target_ids = {
            c.chunk_id for c in chunk_corpus(load_corpus(args.corpus), STRATEGIES[args.to])
        }
        written, problems = apply(args.golden, prop, target_ids)
    except (FileNotFoundError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for p in problems:
        print(p, file=sys.stderr)
    if problems:
        print("nothing written", file=sys.stderr)
        return 1
    print(f"labelled {written} entries for {args.to}; now: make golden-freeze STRATEGY={args.to}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
