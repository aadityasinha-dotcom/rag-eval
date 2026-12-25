# Results

Appended by `evals/run.py` only. Never edit rows by hand (CLAUDE.md rule 5). `—` means the metric was not measured in that run.

| date (UTC) | config | chunking | embedding | retrieval | k | queries (scored/skipped) | recall@k | MRR | nDCG@k | faithfulness | abstain acc | retrieval p50/p95 ms | $/query | commit | run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-16 | baseline-local | fixed512 | bge-small-en-v1.5 | dense | 5 | 53/8 | 0.382 | 0.408 | 0.340 | — | — | 134/150 | — | f45e5e8 | [baseline-local-20261216T213300Z.json](../evals/runs/baseline-local-20261216T213300Z.json) |
| 2026-12-22 | sparse-local | fixed512 | bge-small-en-v1.5 | sparse | 5 | 53/8 | 0.179 | 0.144 | 0.138 | — | — | 152/421 | — | 8acc546 | [sparse-local-20261222T223137Z.json](../evals/runs/sparse-local-20261222T223137Z.json) |
| 2026-12-22 | hybrid-local | fixed512 | bge-small-en-v1.5 | hybrid | 5 | 53/8 | 0.358 | 0.384 | 0.327 | — | — | 185/451 | — | 8acc546 | [hybrid-local-20261222T223150Z.json](../evals/runs/hybrid-local-20261222T223150Z.json) |
| 2026-12-22 | sparse-bm25-local | fixed512 | bge-small-en-v1.5 | sparse/bm25 | 5 | 53/8 | 0.377 | 0.369 | 0.325 | — | — | 198/377 | — | 8acc546 | [sparse-bm25-local-20261222T223532Z.json](../evals/runs/sparse-bm25-local-20261222T223532Z.json) |
| 2026-12-22 | hybrid-bm25-local | fixed512 | bge-small-en-v1.5 | hybrid/bm25 | 5 | 53/8 | 0.401 | 0.446 | 0.374 | — | — | 249/425 | — | 8acc546 | [hybrid-bm25-local-20261222T223546Z.json](../evals/runs/hybrid-bm25-local-20261222T223546Z.json) |
| 2026-12-24 | dense-rerank-local | fixed512 | bge-small-en-v1.5 | dense + bge-reranker-v2-m3 | 5 | 53/8 | 0.505 | 0.522 | 0.468 | — | — | 18991/27363 | — | ab73dbd | [dense-rerank-local-20261224T202614Z.json](../evals/runs/dense-rerank-local-20261224T202614Z.json) |
| 2026-12-24 | hybrid-bm25-rerank-local | fixed512 | bge-small-en-v1.5 | hybrid/bm25 + bge-reranker-v2-m3 | 5 | 53/8 | 0.618 | 0.644 | 0.569 | — | — | 7571/10988 | — | ab73dbd | [hybrid-bm25-rerank-local-20261224T204609Z.json](../evals/runs/hybrid-bm25-rerank-local-20261224T204609Z.json) |
| 2026-12-25 | sections512-local | sections512 | bge-small-en-v1.5 | dense | 5 | 53/8 | 0.421 | 0.395 | 0.351 | — | — | 33/37 | — | 3703755 | [sections512-local-20261225T221443Z.json](../evals/runs/sections512-local-20261225T221443Z.json) |
| 2026-12-25 | sections512-hybrid-bm25-rerank-local | sections512 | bge-small-en-v1.5 | hybrid/bm25 + bge-reranker-v2-m3 | 5 | 53/8 | 0.580 | 0.575 | 0.527 | — | — | 16811/23806 | — | 3703755 | [sections512-hybrid-bm25-rerank-local-20261225T221519Z.json](../evals/runs/sections512-hybrid-bm25-rerank-local-20261225T221519Z.json) |
