# Architecture

How the system is put together, what each component owns, and what happens to a paper between
arriving and being answerable. The README explains the product; this file explains the machinery.

## Components

| File | Owns | Does not |
|---|---|---|
| `kg.py` | Schema, ingestion, entity resolution, relations, claims, retrieval, reasoning, CLI | Import `torch`, `fastapi`, any third-party package |
| `ui.py` | HTTP surface, forms, evidence cards, service status | Re-implement ingestion, retrieval or validation |
| `gliner_server.py` | The frozen `/extract` contract on `127.0.0.1:8001` | Touch the database |
| `embed.py` | Sentence/claim vectors over a JSON-lines stdin protocol | Touch the database |
| `scripts/*.sh` | Start one process, check prerequisites, refuse duplicates | Manage services or daemons |

`kg.py` is the single writer. `ui.py` calls the same functions in-process under one writer lock;
the worker is a separate process that coordinates through the database and a file lock. There is
no message broker, no second database and no vector store.

## Data Flow

```mermaid
flowchart TD
  A[PDF] -->|pdfinfo, pdftotext -layout, OCR fallback| B[canonical text]
  B -->|384/64/320 word chunks| C[chunks]
  C -->|POST /extract| D[GLiNER2 entity spans]
  D -->|offset validation against chunk and canonical text| E[mentions]
  E -->|normalise surface + type| F[entities]
  E -->|cue phrase between two mentions, one sentence| G[relations + verdict]
  B -->|FTS5 rows for chunks, sentences, spans| H[search index]
  C -->|queued, one chunk per model call| I[claims + evidence spans]
  I -->|validated quotes only| J[claims table]
  B -->|sentences and non-sentence claim spans| K[embeddings]
  E --> DB[(SQLite)]
  F --> DB
  G --> DB
  H --> DB
  J --> DB
  K --> DB
```

One ingestion is one transaction: a failure leaves the previous graph byte-identical. Claim
extraction is deliberately outside that transaction — it is queued and committed per chunk.

## Incremental Ingestion

There are two speeds, and they are separated on purpose:

| Stage | Trigger | Cost | Searchable afterwards |
|---|---|---|---|
| PDF → canonical text → chunks → mentions → relations → FTS | `ingest_pdf()` / upload | seconds to ~1 min per paper | yes |
| Structured claims | worker, one chunk per call | ~10 s per chunk | claims appear as they land |
| Embeddings | worker after each paper, or `kg.py index` | ~25 ms per batch of 16 | semantic ranking improves |

A new paper never causes re-indexing of an existing paper. Embedding is incremental by content
hash: a target is current when the same model holds the same text hash at the same span, so a
second pass embeds nothing and a new claim is embedded without a rebuild.

## Database Persistence

SQLite, one file, WAL not enabled (single writer by design), opened `mode=rw` for reads so a
query cannot create or migrate a graph. Schema creation is additive: new tables and
nullable/defaulted columns only. `backup` uses the SQLite backup API and works on a graph in use.

Tables: `papers`, `entities`, `mentions`, `relations`, `claims`, `claim_spans`, `search`
(FTS5), `embeddings`, `claim_runs`, `acquisitions`.

`claim_runs` carries the queue state (`PENDING`, `RUNNING`, `PAUSED`, `COMPLETE`, `FAILED`), the
model the answers belong to, the finished chunk indices, counters and the retry schedule. It is
the same table that always held chunk progress — the queue is a state machine over it, not a
second store.

## Claim Provenance

Every claim row records `extraction_model` and its verbatim evidence span in the canonical text.
The claim id is content-addressed over the statement, so re-extraction cannot duplicate a claim,
and a different number or baseline is a different claim — contradictions coexist.

The run row names the model whose answers its cursor and counters describe. The worker stamps its
own `--model` before asking, and scheduling with a different model restarts a `COMPLETE` paper
from chunk 0 with fresh counters while a stopped run keeps its finished chunks. That is why
switching models cannot silently attribute old answers to the new model.

Not established: whether the two model names present in the production corpus are the same
weights.

## Evidence Validation

Three independent checks, none of which establishes truth:

1. **Span existence** — a mention or claim span is stored only if the chunk text *and* the
   canonical text confirm the same characters. Otherwise it is rejected and counted.
2. **Citation validation** — every `[PAPER:START-END]` in an answer must match a retrieved span;
   anything else is replaced with `[UNVERIFIED CITATION]` and counted.
3. **Deterministic claim checks** — a number the cited passage does not contain, a subject the
   passage does not name, or a sentence subject contradicting the claim subject get
   `[UNSUPPORTED: …]` appended and are listed in the interface.

Each check can disprove an attribution. None proves entailment.

## Local and Distributed Deployment

The product assumes one host has the graph and one Ollama endpoint serves the model. The two can
be different machines; nothing else changes:

- `KG_LLM_URL` points at any Ollama `/api/chat` endpoint; the UI, worker and reasoning all use it.
- `KG_GLINER_URL` points at any server speaking the frozen `/extract` contract.
- `KG_DATA_DIR` moves PDFs and canonical texts off the repository directory (needed when testing
  against a copy of the graph).

The interface binds `127.0.0.1` and has no authentication. It is an operator tool, not a service.
There is no multi-user support and no distributed worker coordination beyond the SQLite claim.

## Backup and Recovery

```bash
python3 kg.py backup /path/to/backup.sqlite3     # consistent copy, graph may be in use
```

Back up the data directory together with the database — claim offsets address the canonical text
files. Restore is `cp backup.sqlite3 knowledge_graph.sqlite3` with the interface and worker
stopped, then `python3 kg.py index-status` to confirm the embedding index matches.

Recovery cases:

- **Worker killed mid-chunk** — the chunk was not committed; it is asked again. Chunk indices are
  appended in the same commit as their claims, so nothing is asked twice and nothing is lost.
- **Worker host dies** — a `RUNNING` row is reclaimed only when its recorded pid is gone.
- **Model endpoint unreachable** — the run returns to `PENDING` with exponential backoff, then
  `FAILED` with the reason after three attempts. The paper and its claims are untouched.
- **Ingestion fails** — the transaction rolls back; the graph is unchanged and the downloaded
  PDF, if any, stays on disk for a retry.

## Model Configuration

| Setting | Binds at | Effect |
|---|---|---|
| `KG_LLM_URL`, `KG_LLM_MODEL` | import | Endpoint and model for answers, reasoning and claims |
| `KG_LLM_TIMEOUT` | import | Per-call bound, seconds (default 180) |
| `KG_GLINER_URL` | import | Extraction endpoint, recorded in each paper's `provenance.endpoint` |
| `GLINER_MODEL_DIR` | server start | Pinned GLiNER2 snapshot; the server refuses to run without it |
| `KG_EMBED_PYTHON` | index pass | Interpreter with `torch`; without it, embeddings are unavailable and retrieval degrades to lexical + graph |
| `KG_EMBED_MODEL_DIR`, `KG_EMBED_THREADS` | index pass | Model location and CPU cap |

Precedence is CLI flag > environment > `kg.local.env` > default. `ui.py` assigns the resolved
values onto `kg` at startup, so the interface and the worker agree.

Both extractors run offline from a local cache: `embed.py` sets `HF_HUB_OFFLINE`, and
`gliner_server.py` refuses a missing snapshot rather than downloading one. Nothing is sent to a
cloud service.
