"""Top-k for one query with whatever retriever a config names. A sanity check,
not a metric: the numbers that count come from evals/run.py.

    python -m retrieval.search "how do I lock a table without waiting" \
        [--config evals/configs/baseline.yaml] [--top-k 5] [--full]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import psycopg

from evals.config import load_config
from ingest import db
from retrieval.factory import build_retriever

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "evals" / "configs" / "baseline.yaml"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m retrieval.search", description=__doc__.splitlines()[0]
    )
    ap.add_argument("query")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--top-k", type=int, default=None, help="override the config's top_k")
    ap.add_argument("--full", action="store_true", help="print whole chunk texts")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
        with db.connect() as conn:
            retriever = build_retriever(cfg, conn)
            hits = retriever.search(args.query, args.top_k or cfg.top_k)
    except (ValueError, RuntimeError, NotImplementedError, psycopg.OperationalError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not hits:
        print(f"no hits: is the index built? (make index CONFIG={args.config})", file=sys.stderr)
        return 1
    print(retriever.name)
    for rank, h in enumerate(hits, start=1):
        body = h.text if args.full else " ".join(h.text.split())[:160] + "..."
        print(f"{rank:2d}. {h.score:.4f}  {h.chunk_id}\n    {body}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
