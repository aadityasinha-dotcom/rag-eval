# Results

Appended by `evals/run.py` only. Never edit rows by hand (CLAUDE.md rule 5). `—` means the metric was not measured in that run.

| date (UTC) | config | chunking | embedding | retrieval | k | queries (scored/skipped) | recall@k | MRR | nDCG@k | faithfulness | abstain acc | retrieval p50/p95 ms | $/query | commit | run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-16 | baseline-local | fixed512 | bge-small-en-v1.5 | dense | 5 | 53/8 | 0.382 | 0.408 | 0.340 | — | — | 134/150 | — | f45e5e8 | [baseline-local-20261216T213300Z.json](../evals/runs/baseline-local-20261216T213300Z.json) |
