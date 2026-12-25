# Trade-offs

## Chunking: fixed512 and chunk identity

**Chunks never span documents.** A strategy is a pure function of one
document's normalized text. The `c<n>` counter restarts at 0 per document, and
the last chunk is whatever remains (possibly shorter than 512 chars). Adding,
removing or editing other files cannot change a document's chunks; this is
asserted in `tests/test_chunk.py`.

**`<doc>` is the file path relative to `corpus/`, extension stripped**, e.g.
`corpus/pg16/ddl.html` -> `pg16/ddl#c0`. Renaming or moving a file re-ids every
chunk in it and is a re-label event.

**Ids are positional, not content hashes.** `c<n>` is "the window starting at
offset 448 * n". Editing a document leaves chunks before the edit identical,
keeps the ids of chunks after it, but may change their text and the number of
trailing chunks. Golden entries citing those ids must be re-labelled (rule 7).
Alternatives considered:

- *Content-hash ids* survive edits elsewhere in the doc, but are unreadable
  during hand-labelling and still break whenever the cited chunk itself
  changes. Rejected.
- *Section-anchored ids* (`<doc>#<heading>#c<n>`) are more edit-tolerant but
  need a structure-aware parser; that is the semantic-chunking variant, a later
  config, not the baseline.

Each chunk carries `text_hash` (sha256 of its text). `evals/golden.lock.json`
records that hash for every chunk the golden set cites, written by
`make golden-freeze` after labelling; `make golden-check` fails if any cited
chunk's text no longer matches, so a corpus edit or chunker change is caught
before it silently scores against moved text. Accepting a change is explicit
(`FORCE=1`) and follows re-labelling, never precedes it.

**Why a plain Python window rather than a LlamaIndex splitter.** LlamaIndex is
allowed for node parsing, but its splitters are sentence/token aware and their
output depends on tokenizer and library version. The baseline is meant to be
the dumbest reproducible thing; a 10-line character window keeps determinism
entirely in this repo. Smarter splitting arrives as its own strategy and row.

**One file = one document.** LlamaIndex's MarkdownReader splits a file into
one Document per header and PDF readers split per page. `ingest/parse.py`
re-joins those per file so `<doc>` always means a file.

## Corpus: PostgreSQL 16 HTML docs

**Source.** There is no separate docs tarball for 16.x; the release source
tarball ships prebuilt HTML under `doc/src/sgml/html/`. `make fetch` downloads
`postgresql-16.15.tar.gz`, verifies the published sha256, and extracts only
that directory, flat into `corpus/`, so `<doc>` is the page name
(`sql-createtable`, `ddl-basics`). Pinning 16.15 matters: a point release can
reword pages and would shift chunk ids.

**Parsing.** The pages are DocBook output: `<div class="sect1">`, no
`<section>` tags, so LlamaIndex's HTMLTagReader would return no text.
`ingest/parse.py` plugs a small BeautifulSoup reader into SimpleDirectoryReader
that drops the Prev/Up/Next navigation blocks and heading permalink glyphs,
starts a new line at block elements only (so `<code>` and `<em>` stay inside
their sentence), and collapses blank-line runs. Indentation inside `<pre>` is
lost; accepted for the baseline.

**Scope notes for the golden set.** `bookindex` (the alphabetical index) and
the 17 `release-*` pages are chunked like everything else. They are poor
retrieval targets and good distractors; exclude them from the corpus later only
as a measured config change, not silently.

## Index schema (step 4)

Two tables, both keyed by strategy name so several chunkings coexist and a
config picks one: `chunks(strategy, chunk_id, ...)` with a generated
`tsvector` column for sparse retrieval, and `embeddings(strategy, chunk_id,
model, ...)` with an untyped `vector` column so models of different dimension
share one table (queries always filter by model). No ANN index for the
baseline: an exact scan over ~16k rows costs a few milliseconds and keeps
recall numbers free of HNSW approximation; adding one is a config change to
measure later.

Indexing is incremental. Chunk rows are rewritten only when `text_hash`
changes, stale ids are deleted (embeddings cascade), and a vector is computed
only when its chunk has none for that model or the hash moved. Vectors are
also cached on disk by sha256(text), so a chunking change re-embeds only
genuinely new text and an unchanged corpus makes zero API calls.

`hash64` is a deterministic bag-of-words embedder for tests and the
`smoke-hash64` config. It exercises the pipeline end to end without a key or
network; its retrieval numbers are meaningless and must never land in
results.md as if they were a variant.

## Harness and generation (step 7)

`evals/run.py` is the only writer of `docs/results.md`. A row carries every
retrieval metric it measured and a `—` for anything it did not (faithfulness
until Ragas is wired in, $/query until llmobserve is). Each run also writes
`evals/runs/<config>-<utc>.json` with per-query ids, scores and answers, and
records the git commit, so a row can be traced to code, config, prompt
version and the exact retrieved ids.

**Generation model.** CLAUDE.md does not name one; the baseline uses Claude
(`claude-opus-5-5`) through the Anthropic SDK with the model as a config field
(`generation:`). Thinking is left at the model default with `effort: medium`;
the system prompt is cached. Server-side refusal fallbacks are deliberately
not enabled: a fallback would answer some questions with a different model
inside a row that claims one config. A `refusal` stop reason is recorded as
such instead.

**Abstain accuracy** is reported alongside faithfulness: the fraction of
answered queries where the model abstained exactly when the golden entry is
unanswerable. It is a cheap, judge-free check on refusal behaviour, not a
substitute for faithfulness.

## Faithfulness (Ragas)

`evals/metrics/generation.py` wraps Ragas' Faithfulness: the judge splits an
answer into statements and checks each against the retrieved chunks; the
score is the supported fraction. Choices:

- **Judge is a config field, default `claude-sonnet-4-6`, never the answer
  model.** A separate judge limits self-preference. 4.6 was chosen over 5.5
  because Ragas drives the judge through instructor with sampling parameters;
  Claude 4.7+ rejects temperature and 5.5 rejects forced tool use. The wrapper
  uses instructor's JSON mode and sends temperature 0 only to models that
  accept it, so a 5.5 judge also works, just without pinned sampling.
- **Only real answers are judged.** An abstention or an API refusal has no
  claims to verify; it scores None and the results cell shows the mean with
  `n=` so the coverage is visible next to the number.
- **Ragas pins.** `langchain-community<0.4`: Ragas 0.4.3 still imports a
  Vertex AI module that langchain-community 0.4 removed.

## Instrumentation (llm-metrics)

CLAUDE.md calls the SDK `llmobserve`; its published name is `llm-metrics`
(import `llm_metrics`). It is an optional extra (`observe`) and
`evals/instrument.py` is a thin shim that imports it only when
`LLM_METRICS_API_KEY` is set, so the repo runs without the SDK installed at
all. Per golden query: one root span, a `retrieval` observation, the
generation from the wrapped Anthropic client, and recall/MRR/nDCG/abstained
as `heuristic` scores plus faithfulness as an `llm_judge` score. The judge's
own calls are not traced: they are eval overhead, not $/query. Embedding
calls are traced only at query time, not during indexing, for the same
reason. The SDK does no cost math; `$/query` in results.md stays blank until
a read-back from the platform exists, and the run file keeps trace ids for it.

## Keyless baseline (bge-small-en-v1.5)

`baseline-local.yaml` swaps only the embedder: `BAAI/bge-small-en-v1.5`
(384-d) run on CPU via fastembed/ONNX, no API key, no PyTorch. It exists so
a real first row can land before any key does. It is a row of its own,
labelled with its embedder, not a proxy for the `text-embedding-3-small`
baseline; when that key arrives the two rows are a free embedder comparison
with everything else held fixed. Queries and passages are embedded the same
way (no instruction prefix); bge v1.5 documents that as acceptable.

## Sparse and hybrid (first ablation)

Four rows, one variable each, all keyless (bge-small-en-v1.5 on the dense
side). The sparse side is Postgres full-text search over the generated
`tsv` column; the query is `plainto_tsquery` with its `&` rewritten to `|`,
because AND semantics return nothing for most natural-language questions.

**`sparse` / `hybrid` rows use `ts_rank_cd`.** Postgres' built-in rank has no
inverse document frequency: in "Is serial a real data type?" the words
`type`, `data`, `real` and `serial` weigh the same, so chunks dense in common
words win. The run files show it: the right page is in the top 5 for 24/53
queries, against 47/53 for dense. Fusing that into dense (RRF, k=60, 20
candidates a side) pulled dense down, not up.

**`sparse/bm25` and `hybrid/bm25` rows use Okapi BM25 in SQL** (k1=1.2,
b=0.75). `ingest/index.py` refreshes `lexeme_df` (document frequency per
lexeme, via `ts_stat`) and `strategy_stats` (chunk count, mean length) after
every chunk upsert; the query unnests each candidate chunk's tsvector for the
query lexemes and sums the standard term formula. Document length is the
chunk's distinct-lexeme count, the same measure as the mean, so normalisation
is self-consistent. A new `sparse_scoring` config key selects the scorer;
the results column shows it only when it is not the `ts_rank_cd` default the
first two rows used.

Why RRF and not a weighted score sum: cosine similarity and BM25 are on
unrelated scales, and any linear mix would be a tuned constant pretending to
be a method. RRF uses ranks only; its one constant is the paper's.

What the rows say so far: BM25 alone is within a few points of dense, and
hybrid with BM25 is the first config to beat the baseline on every retrieval
metric. The per-query picture is modest, a handful of queries each way, so
the gain should be read as "does not hurt, helps on identifier-heavy
questions" rather than a step change. The dominant failure from the baseline
analysis (right page, wrong chunk) is untouched, which is what reranking
and section-aware chunking are for.

Latency: BM25 costs about 60 ms more than `ts_rank_cd` per query because it
unnests every candidate's tsvector; with OR semantics a question with common
words has thousands of candidates. Still well under the dense query's CPU
embedding time. Acceptable for an eval harness; the `/query` phase can
revisit it.

## Reranking (cross-encoder)

`rerank: bge-reranker-v2-m3` wraps whatever first stage the config names:
the base retriever returns `candidates` hits (20), the cross-encoder scores
every (query, chunk) pair, and the top `top_k` by that score is the result.
Two rows, one variable each: `dense-rerank-local` adds the reranker to the
dense baseline, `hybrid-bm25-rerank-local` adds it to the best hybrid.

Why this is the right lever for the baseline's failure: after the first row,
35 of 41 non-hits had the right page in the top 5 but the wrong chunk of it.
A bi-encoder scores a chunk by vector proximity to the question and cannot
tell two neighbouring windows of the same page apart; a cross-encoder reads
question and chunk together and can. A wider pool (20, not 5) is what lets
a chunk the first stage ranked 9th reach the top 5.

Model choice follows the CLAUDE.md stack: `BAAI/bge-reranker-v2-m3`, run as a
local ONNX model through fastembed (same `local` extra as the embedder, no
key, no service). It is a 568M-parameter model, 2.3 GB on disk, and on CPU it
dominates query latency; the `retrieval p50/p95` column records that
honestly. `bge-reranker-v2-m3-int8` and `ms-marco-MiniLM-L-6-v2` are
registered as cheaper alternatives for a later latency/quality row. Scores
are cached in sqlite by (model, query, chunk text), so re-running a config
over an unchanged index is free; the first run pays once per pair.

What reranking cannot fix: a relevant chunk that the first stage did not put
in the pool. The six queries where no retriever found the page at all stay
missed; recall@5 is bounded above by recall@20 of the stage below. That bound
is itself a useful number to read off the run files when deciding whether a
wider pool or a better first stage is the next variable.

## Section-aware chunking (sections512)

`sections512` keeps the 512-character budget of the baseline and changes
only where the cuts fall. The parser now records the character offset of
every DocBook heading (h1–h6) next to the unchanged page text; the strategy
cuts at each heading, packs whole paragraphs greedily up to 512 characters
inside a section, splits an over-long paragraph at sentence ends, and only
cuts mid-sentence when a single sentence exceeds the budget. Chunks are
contiguous, non-overlapping slices of the page, so the baseline's duplicated
64-character seams are gone. Against fixed512's 15,902 chunks it makes
19,169: median 403 characters, with about 1,300 under 100 characters, mostly
page-title chunks and short "See Also" sections. Those tiny chunks are kept
rather than merged, because merging across a heading is exactly what the
strategy exists to avoid.

**Re-labelling (rule 7).** New boundaries mean new ids, so every answerable
golden entry was labelled again for `sections512`. The tool
(`evals/relabel.py`) projected each cited fixed512 span onto the new chunks
and printed every overlapping candidate with its text; the labeller read
them and chose the chunks whose text states the reference answer. 33 of 53
selections differ from the mechanical overlap default, which is why the
default was never going to be enough: a 512-character window often cited
for one sentence also covers a title, a synopsis or an unrelated paragraph,
and those became separate chunks. Label counts stayed comparable (86 chunk
references under fixed512, 88 under sections512), so recall@5 is not made
systematically easier or harder by the number of relevant chunks per
question. A recurring pattern worth knowing when reading the results: a
parameter's name is sometimes the last line of one chunk and its meaning
the first paragraph of the next (`log_min_duration_statement`,
`idle_in_transaction_session_timeout`, `deadlock_timeout`); both chunks are
labelled, because the question cannot be answered without the name.

Labels live beside the base ones in `relevant_chunk_ids_by_strategy`, with a
separate lock file per strategy, so the fixed512 rows remain reproducible
and both label sets drift-check independently.
