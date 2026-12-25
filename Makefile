.PHONY: dev down pg-start pg-stop pg-status fetch index eval lint test chunks grep golden-check golden-freeze golden-relabel golden-relabel-apply search misses

UV ?= uv

dev:              ## postgres 16 + pgvector via docker compose
	docker compose up -d --wait

down:
	docker compose down

pg-start:         ## embedded postgres 16 + pgvector, no docker (data in .pg/)
	$(UV) run --extra pg python scripts/pg_embedded.py start

pg-stop:
	$(UV) run --extra pg python scripts/pg_embedded.py stop

pg-status:
	$(UV) run --extra pg python scripts/pg_embedded.py status

fetch:            ## download corpus per scripts/sources.txt
	python3 scripts/fetch_corpus.py

chunks:           ## browse chunks: make chunks DOC=doc3 [STRATEGY=fixed512]
	$(UV) run python -m ingest.chunk --strategy $(or $(STRATEGY),fixed512) --show $(DOC)

grep:             ## find chunk ids containing a phrase: make grep Q="NOWAIT"
	$(UV) run python -m ingest.chunk --strategy $(or $(STRATEGY),fixed512) --grep "$(Q)"

golden-check:     ## validate evals/golden.jsonl against current chunk ids
	$(UV) run python -m evals.golden --check --strategy $(or $(STRATEGY),fixed512)

golden-freeze:    ## record cited chunks' text hashes (drift check); FORCE=1 to accept changes
	$(UV) run python -m evals.golden --freeze --strategy $(or $(STRATEGY),fixed512) $(if $(FORCE),--force,)

golden-relabel:   ## candidates for re-labelling under another chunking: make golden-relabel TO=sections512 OUT=proposal.json
	$(UV) run python -m evals.relabel --to $(TO) --propose $(or $(OUT),relabel-$(TO).json)

golden-relabel-apply: ## write a reviewed proposal's selections into golden.jsonl: make golden-relabel-apply TO=sections512 OUT=proposal.json
	$(UV) run python -m evals.relabel --to $(TO) --apply $(or $(OUT),relabel-$(TO).json)

index:            ## ingest corpus per config: make index CONFIG=evals/configs/baseline.yaml
	$(UV) run python -m ingest.index $(CONFIG)

search:           ## top-k for a query with a config's retriever: make search Q="lock a table" [CONFIG=...]
	$(UV) run python -m retrieval.search "$(Q)" --config $(or $(CONFIG),evals/configs/baseline.yaml)

eval:             ## make eval CONFIG=evals/configs/baseline.yaml [GENERATE=1] [FAITHFULNESS=1]
	$(UV) run python -m evals.run $(CONFIG) $(if $(GENERATE),--generate,) $(if $(FAITHFULNESS),--faithfulness,)

misses:           ## where retrieval failed in the newest run (or RUN=evals/runs/x.json)
	$(UV) run python -m evals.misses $(RUN)

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run mypy

test:
	$(UV) run pytest -q
