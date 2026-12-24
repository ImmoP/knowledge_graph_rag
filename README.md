# knowledge_graph_rag — Incremental Knowledge Graph and Hybrid Retrieval for Scientific Literature

A local system that ingests scientific publications into a persistent knowledge graph and
answers questions with evidence-grounded reasoning and citations that resolve to exact
character offsets in the source paper. It also includes the benchmark that motivated its
design: whether graph retrieval outperforms vector retrieval on questions requiring several
hops across related entities.

The repository has two layers:

| Layer | Where | What it does |
|---|---|---|
| **Product** | `kg.py`, `ui.py` | Ingests a PDF, extracts entities, relations and claims with exact offsets, answers questions with validated citations |
| **Corpus + benchmark** | `src/`, `ontology.yaml`, `gold_set/`, `eval/` | Builds the citation corpus, defines the ontology, extracts over it and measures graph retrieval against vector retrieval |

The product uses the standard library plus two local model runtimes. The benchmark layer is the
research project that produced the corpus, the ontology and the gold set. Each layer is
documented where it lives; this file focuses on the product, since that is the shipped
application.

Each paper is integrated incrementally, linked to what the graph already holds, and made
searchable immediately. Adding knowledge never retrains or replaces the language model; the
model only reads the growing store.

## Research Workspace

Start with **Paper library → Add a paper** to upload a PDF, or search arXiv in **Discovery**.
You can ask questions as soon as a paper is indexed. The library shows how many chunks the
claim extractor has processed and how many claims it rejected. Sort by title, integration
date or claim count. If the interface can't verify a title, it shows the paper ID.

In **Research**, choose **Fast** for a direct answer from the local model. **Reasoning**
breaks complex questions into parts and separates evidence from inferences, assumptions
and calculations. **Solve** also identifies gaps and suggests papers. You decide which
papers to acquire.

Select a numbered citation to read the passage and its character offsets in the **Evidence
inspector**. On a wide screen the inspector sits beside the answer. On a phone it follows
the answer. **Back to citation** returns you to the sentence you were checking.

![Desktop Reasoning answer comparing shade temperatures, with cited passages alongside it](docs/screenshots/research.png)

<img src="docs/screenshots/mobile.png" width="360" alt="Mobile Research workspace in dark mode with the mode selector and recent papers">

The screenshots use fictional papers and measurements. Model responses came from offline
fixtures, not live inference.

Use **Entities** to find related papers and **Claims** to inspect extracted statements.
**Processing & stats** shows queue progress across the library. Open **System** from the
header to see which services are unavailable. The workspace follows your device's light
or dark theme.

## Overview

The engine provides three capabilities over one SQLite database and one code path:

- **Ingestion:** an arbitrary PDF becomes canonical text, entity mentions with exact character
  offsets, cue-grounded relations, structured claims and a full-text index in one transaction.
- **Retrieval:** hybrid entity-graph traversal, FTS5 over canonical text and optional semantic
  (embedding) ranking, fused under a character budget.
- **Reasoning:** a bounded pipeline that decomposes a question, retrieves evidence per part,
  computes arithmetic where warranted and verifies every citation it produces.

PDF ingestion and claim extraction are separate stages. `ingest-pdf` writes canonical text,
entity mentions, relations and the full-text index in one transaction and queues a `claim_runs`
row as `PENDING`; the background worker later extracts structured claims chunk by chunk. The
paper is searchable and answerable before claims exist.

Everything extracted is labelled `UNVERIFIED_EXTRACTED`. A validated citation proves the quoted
characters exist in the cited paper; it does not prove the paper supports the sentence.

## Motivation and Project Objective

Reading a field means tracking hundreds of claims, their baselines and conditions, and the paper
each came from. A standalone language model cannot keep up with new literature: its knowledge is
fixed at training time, its attributions can drift, and it cannot reliably show where a sentence
came from.

The goal is an auditable knowledge base that grows through normal use:

- every assertion carries its paper and the exact character span that states it;
- adding a paper costs one ingestion, not a training run;
- retrieval and reasoning are bounded, inspectable steps, not an opaque prompt;
- contradiction is representable: two papers disagreeing are two rows, not an overwrite.

The system is built for working practice: you can integrate a new paper and then retrieve,
combine and reason over accumulated knowledge with traceable evidence.

## Core Capabilities

| Capability | What it does |
|---|---|
| PDF ingestion | Text layer first, OCR fallback; hash-based duplicate refusal; atomic commit |
| Entity extraction | Frozen GLiNER2 over four labels (`method`, `dataset`, `task`, `metric`), exact offsets |
| Entity resolution | Whitespace/case/punctuation normalisation only; never merges across types |
| Relation extraction | Explicit cue phrases between two mentions in one sentence; never co-occurrence |
| Structured claims | Subject/predicate/role/value/baseline with a verbatim evidence span, validated |
| Incremental enrichment | A separate background stage extracts claims from a durable per-chunk queue |
| Hybrid retrieval | Graph + FTS5 + optional embeddings, fused and budgeted |
| Grounded answers | Citation validation plus deterministic number/subject checks |
| Scientific reasoning | Decomposition, per-part evidence, arithmetic, finding labels, verification |
| Literature discovery | arXiv search, licence gate, selection, acquisition, integration |
| Local interface | Browser UI over the same engine; binds `127.0.0.1`, no authentication |

## Corpus and Benchmark Layer

The benchmark layer lives in `src/` and is unchanged by the product work. It answers the
original question: does graph retrieval outperform vector retrieval when the question requires
several jumps across related entities? Answering it required a corpus containing those citation
paths, so corpus construction came first.

The corpus is 182 works on retrieval-augmented generation, selected from 1,598 OpenAlex
candidates by k-core of the internal citation graph: **16.1% internal citation density**, median
20.0% per work, 19 isolated works, 83% with reachable full text. Papers arrive through OpenAlex
metadata, then arXiv or ACL Anthology sources. Two identities of the same paper are merged and
the higher-citation record is kept.

That layer requires Neo4j and pgvector (`docker-compose.yml`, `scripts/infra_up.sh`); its
dependencies are in `requirements.txt`. The full account, covering corpus construction, the
four data-quality failures and their fixes, the cost model and reproduction commands, is in
[`README_CORPUS.md`](README_CORPUS.md), kept verbatim from the benchmark work.

The two layers share one ontology. `ontology.yaml` defines the same four extracted entity types
the product's extractor emits (`method`, `dataset`, `metric`, `task`) and the typed relations
between them, so a corpus extracted by either path describes entities the same way.

## System Architecture

```mermaid
flowchart LR
  P[Scientific<br/>publications] --> I[PDF ingestion<br/>text layer / OCR]
  I --> C[Canonical text<br/>+ exact offsets]
  C --> E[Entity extraction<br/>GLiNER2, 4 labels]
  E --> CL[Structured claims<br/>+ evidence spans]
  C --> F[FTS5 index<br/>chunks, sentences, spans]
  CL --> V[Semantic embeddings<br/>BGE-small, CPU]
  E --> G[(Persistent knowledge graph<br/>SQLite)]
  CL --> G
  F --> G
  V --> G
  G --> R[Hybrid retrieval<br/>graph + lexical + semantic]
  R --> S[Evidence-grounded<br/>scientific reasoning]
  S --> A[Answer + validated<br/>citations]
```

The application runs as one process family. Two local model runtimes are required: GLiNER2
(`gliner_server.py`) and an Ollama `/api/chat` server. External services are optional and used
only by the features that call them: the arXiv API for literature discovery and Ollama Cloud
for approved cloud reasoning. Embeddings run in a local child process (`embed.py`).

| File | Responsibility |
|---|---|
| `kg.py` | The engine: schema, ingestion, retrieval, claims, reasoning, CLI (standard library only) |
| `ui.py`, `ui.css`, `ui.js` | Browser workspace over `kg.py`; keep all three files together |
| `gliner_server.py` | Local CPU GLiNER2 extractor behind `POST /extract` |
| `embed.py` | Embedding child process (`stdin`/`stdout` JSON lines), isolated from the engine |

Data flow, ingestion states, provenance fields and recovery are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). The benchmark layer's contracts are the 16
specifications in [`docs/specs/`](docs/specs/), led by
[`implementation-spec.md`](docs/specs/implementation-spec.md).

## Scientific Knowledge Representation

The graph is relational and content-addressed; every row traces to source characters:

- `papers` — identity (`ARXIV:<id>` or `PDF:<sha prefix>`), canonical text path and hash, PDF
  hash, extraction label, JSON `provenance` (engine, pages, chunk policy, endpoint, model).
- `entities` — `entity_id = sha256(norm_surface, type)`; a surface under two types stays two
  entities.
- `mentions` — `mention_id = sha256(paper_id, type, start, end)`, with the exact span.
- `relations` — subject mention, cue-grounded predicate, object mention, evidence span, and a
  `SUPPORTED`/`FLAGGED` validation verdict that is stored rather than deleted.
- `claims` — one structured statement: subject, predicate, object, value, unit, baseline,
  conditions, limitation, role, evidence offsets, extraction model, status. Identity is
  content-addressed over the statement, so a repeated finding is one claim with several spans
  and a different number is a different claim.
- `search` — FTS5 rows for chunks, sentences, mention surfaces and relation evidence, sharing
  the same offsets as the graph.
- `embeddings` — one vector per statement, keyed by `(source_type, source_id, model)` with a
  content hash re-checked against the canonical text before use.
- `claim_runs` — the durable extraction queue: state, model, finished chunk indices, counters.

Canonical texts and PDFs live beside the graph (`KG_DATA_DIR`), not inside it, because claim
offsets reference them. If they are lost, the offsets no longer resolve.

## Automatic Literature Acquisition

Papers can be discovered and integrated without manual download:

```bash
python3 kg.py discover "KV-cache quantization for inference" --limit 20
python3 kg.py select-publication 2309.06180
python3 kg.py acquire --limit 1
```

Discovery uses arXiv only, paced at the API's ≥3 s minimum interval, with bounded results and
batch size. Ranking combines abstract cosine from the existing embedder with lexical overlap.
Scores order reading; they are not a quality measure. A licence gate reads the abs page:
CC BY / BY-SA / BY-NC / CC0 integrate; no-derivatives terms, arXiv's non-exclusive distribution
licence and unstated terms are refused unless explicitly overridden. Duplicates are
detected by arXiv id and by the arXiv stamp inside canonical text, so a paper previously
uploaded as a PDF is recognised. Everything after the download is the existing ingestion path.

## Hybrid Retrieval

Retrieval answers a question from four independent signals, then deduplicates by span so a
passage found twice costs the budget once:

1. **Graph seeds** — entities whose normalised name appears in the question.
2. **Graph traversal** — relations touching those entities, one hop further (depth 2 default).
3. **Full text** — FTS5 over canonical chunks, sentences, mention surfaces and relation evidence.
4. **Semantic** — cosine over sentence and claim embeddings, fused with FTS5 by reciprocal rank.

Results are cut to a character budget (6000 by default). Every passage records `via`
(`graph`/`text`/`semantic`/`combined`). Embeddings are optional; without them, ranking is
unchanged from the graph and lexical baseline.

## Evidence-Grounded Scientific Reasoning

`kg.py reason` runs a bounded sequence of steps:

1. **Plan** — one bounded call returns objective, constraints, variables and ≤4 subquestions; a
   malformed plan falls back to the question's own conjunctions and says so.
2. **Evidence** — each subquestion retrieves under its own reserved share; one refinement round.
3. **Quality** — spans re-read from canonical text, bibliography spans refused, claim fields kept
   only where the quoted sentence states them.
4. **Synthesis** — one call returns findings labelled `DIRECT`, `DERIVED`, `ASSUMPTION` or
   `HYPOTHESIS`, plus conflicts and missing evidence.
5. **Verify** — citation existence; a `DIRECT` statement resting on two papers is relabelled
   `DERIVED`; numbers must occur in a cited passage; a named subject absent from the premise set
   is flagged.

Arithmetic from a stated parameter count and bit width is computed from an AST whitelist and
labelled `COMPUTED`, never mixed with published numbers. Bounds: ≤4 subquestions, 1 refinement,
2 model calls, one 300 s deadline, one generation lock.

Verification can disprove an attribution. It cannot prove entailment, and the interface says so.

## Optional Cloud Reasoning

Local inference remains the default and never falls back to cloud. Reasoning and Solve can
optionally use an Ollama Cloud synthesis backend over the existing `llm_chat` seam; GLiNER2,
embeddings, retrieval, claim extraction and graph storage are unchanged.

- **Exact-payload approval.** Cloud synthesis first runs local retrieval and builds the exact
  request body (question, prompt and retrieved passages). The interface shows the payload,
  endpoint, model and SHA-256 and transmits nothing until you approve it. Each later cloud call,
  such as a Solve refinement, is a different payload and needs its own approval.
  The CLI prints the payload and exits with code `3`; re-run with
  `--approve-payload <sha256>` to approve it. An identical approved payload is replayed from the
  in-process cache rather than uploaded twice.
- **Bounds and privacy.** Only the approved synthesis payload is transmitted: no full document,
  database, or credential. The API key is sent only as an `Authorization` header, is never
  printed or logged, and lives in the git-ignored `kg.local.env` or the environment. Cloud calls
  are bounded by call count, completion tokens (`num_predict`) and per-call timeout.
- **Provider errors.** An HTTP error, timeout or missing credential reports the failure; the
  graph, stored claims and evidence are unchanged.
- **Displayed metadata.** Results show the backend, model, model latency and provider token
  usage when available.

```bash
# show the exact payload and hash without sending it (exits 3)
python3 kg.py reason --backend cloud "Develop a strategy for a 4B model on a 6 GB GPU"

# in an interactive terminal, the same command prints the payload and asks for `yes`
# to approve it. Non-interactively, pass the exact hash of the payload you reviewed:
python3 kg.py reason --backend cloud --approve-payload <sha256> "..."

# or show and approve in the same interactive invocation for Solve
python3 kg.py solve --backend cloud "Develop a strategy for a 4B model on a 6 GB GPU"
```

A hash approves only the payload it hashes. If local planning produces a different payload, for
example after generating a new plan, the command refuses, prints the new payload and requires
approval again; nothing is sent.

In **Research**, choose **Reasoning** or **Solve**, set **Backend** to **Cloud** and select
**Prepare for review**. Fast always runs locally. Local mode needs no cloud credentials.

## Installation and Requirements

Requirements: Python 3.11+ (standard library only), a PDF toolchain and two local model runtimes:

| Component | Requirement | Measured on the reference host |
|---|---|---|
| Engine, interface | Python 3.11+, no third-party packages | — |
| PDF pipeline | `pdftotext`, `pdfinfo`, `pdftoppm` + `tesseract` for scans | — |
| GLiNER2 extractor | Separate venv with `torch`, `transformers`, `gliner2`; 747 MB snapshot | ~19 s load, ~1.1–1.3 GB RSS, 1.7–2.7 s per 384-word chunk |
| Embedder | Separate venv with `torch`, `transformers`; 133 MB model | ~25 ms per batch of 16; 2857 vectors indexed in 118.8 s cold |
| Language model | Any Ollama server exposing `/api/chat` | ~9.8 s per claim chunk, 132 chunks in ~21.5 min |

The benchmark layer needs more: `pip install -r requirements.txt` (Neo4j driver, pgvector, the
pinned `torch`/`transformers` pair) and, for the tests that reach a store,
`scripts/infra_up.sh` to bring up the Compose stack.

Reference host: MacBook Air, Intel i5, 8 GB RAM, CPU inference for both extractors, Ollama on a
second machine over a private network. These are operational observations on one machine, not a
controlled benchmark. A 16 GB machine with an SSD is a comfortable minimum; expect the extractor
to be the slowest step on CPU.

Setup commands: [`docs/QUICKSTART.md`](docs/QUICKSTART.md).

## Configuration

Copy the example and edit it:

```bash
cp kg.local.env.example kg.local.env     # git-ignored
```

| Variable | Purpose | Default |
|---|---|---|
| `KG_LLM_URL` | Ollama `/api/chat` endpoint (UI, worker, reasoning) | `http://127.0.0.1:11434/api/chat` |
| `KG_LLM_MODEL` | Model name; recorded with every claim it extracts | `qwen3:4b-instruct` |
| `KG_GLINER_URL` | GLiNER2 `/extract` endpoint | `http://127.0.0.1:8001/extract` |
| `KG_GLINER_PYTHON` | Interpreter with `torch`+`gliner2` for the local server | `./.venv-gliner/bin/python` |
| `GLINER_MODEL_DIR` | Pinned GLiNER2 snapshot directory | Hugging Face cache |
| `KG_EMBED_PYTHON` | Interpreter with `torch`+`transformers` for embeddings | current interpreter |
| `KG_EMBED_MODEL_DIR` | Embedding model directory | Hugging Face cache |
| `KG_EMBED_THREADS` | CPU threads for the embedder | `2` |
| `KG_DATA_DIR` | Stored PDFs and canonical texts | repository root |
| `KG_LLM_TIMEOUT` | Per-call model timeout, seconds | `180` |
| `KG_REASON_BACKEND` | Default reasoning backend: `local` or `cloud` | `local` |
| `KG_CLOUD_LLM_URL` | Ollama Cloud chat endpoint | `https://ollama.com/api/chat` |
| `KG_CLOUD_LLM_MODEL` | Cloud synthesis model | `deepseek-v4.1-flash:1214` |
| `KG_CLOUD_LLM_API_KEY` | Cloud credential (env or git-ignored file only; never logged) | empty |
| `KG_CLOUD_LLM_TIMEOUT` | Per-call cloud timeout, seconds | `180` |
| `KG_CLOUD_LLM_MAX_CALLS` | Cloud call bound per reasoning run | `4` |
| `KG_CLOUD_LLM_MAX_TOKENS` | Completion token bound per cloud call | `4096` |

Precedence: **CLI flag > environment > `kg.local.env` > built-in default**. The file is read at
import; the environment is never overwritten by it. `KG_CONFIG_FILE` points at a different file.
`python3 kg.py config` prints the resolved settings, any ambient override that conflicts with
`kg.local.env` (the environment still wins, but is reported), the database path and the
protected-corpus state: all four required registries must be readable or the check fails closed
and refuses every arXiv id.

The UI and the worker read the same values, so they cannot disagree about which endpoint or
model they use. If you point `KG_LLM_MODEL` at a different model after a paper is complete, the
queue re-asks that paper from chunk 0 with fresh counters: the row records the model its answers
belong to, so no existing claim is silently attributed to a model that never produced it.

## Quick Start

```bash
# one-time: interpreters, models, local settings
python3 -m venv .venv-gliner && .venv-gliner/bin/pip install torch transformers 'gliner2[local]'
python3 -m venv .venv-embed   && .venv-embed/bin/pip install torch transformers
cp kg.local.env.example kg.local.env      # then set GLINER_MODEL_DIR and KG_EMBED_PYTHON

# three terminals, from anywhere
scripts/start-gliner.sh
scripts/start-worker.sh
scripts/start-ui.sh                       # http://127.0.0.1:8765
```

The scripts resolve the repository root themselves, load `kg.local.env`, check their
prerequisites with an actionable message, and refuse to start a second copy of the same
application. `start-worker.sh` and `start-ui.sh` pass their arguments through to `kg.py
claims-run` and `ui.py`.

## Usage Examples

```bash
# integrate a PDF, then let the worker enrich it in the background
python3 kg.py ingest-pdf paper.pdf
python3 kg.py claims-queue && python3 kg.py claims-run --once

# ask, with citations validated against retrieved spans
python3 kg.py ask "How does KTO differ from DPO?"

# see the evidence without calling a model
python3 kg.py retrieve "What connects The Pile and GPT-3?" --budget 4000

# graph inspection
python3 kg.py stats
python3 kg.py search pile
python3 kg.py papers-for "the pile"
python3 kg.py cross-paper
python3 kg.py neighbors "The Pile"
python3 kg.py claims FlashAttention --limit 10
python3 kg.py evidence ARXIV:2402.01306 8203 8371

# reasoning with per-part evidence and arithmetic
python3 kg.py reason "Estimate the 4-bit weight storage of a 4B-parameter model"

# gap-driven problem solving (preview is read-only; acquire only when explicitly authorised)
python3 kg.py solve "Develop a strategy for running a 4B model on a 6 GB GPU" --iterations 2 --gaps 5
python3 kg.py solve "Develop a strategy for running a 4B model on a 6 GB GPU" --acquire-id 2412.06198 --acquire 1
python3 kg.py config

# In Research, choose Solve to review recommendations and approve papers individually.
python3 ui.py

# maintenance
python3 kg.py backup /path/to/backup-$(date +%Y%m%d).sqlite3
python3 kg.py index-status
```

Exit codes: `ask` returns `0` answered, `1` no evidence (no model call), `2` endpoint
unreachable. `ingest-pdf` returns `0` ingested or already present, `2` extraction failed with the
graph unchanged.

## Status

The product implements graph storage, PDF ingestion, hybrid retrieval, the web interface,
background claim extraction, semantic retrieval, evidence-grounded reasoning, the local
extractor, arXiv acquisition, gap-driven solving, interactive knowledge expansion and optional
cloud reasoning with exact-payload approval.

Detailed implementation reports are in `KG_0*_REPORT.md`, `KG_10_*.md`,
`KG_11_IMPLEMENTATION_REPORT.md`, `KG_12_IMPLEMENTATION_REPORT.md`,
`KG_13_MODEL_COMPARISON_REPORT.md` and `KG_14_CLOUD_REASONING_REPORT.md`.

A local knowledge base, measured read-only on 2026-12-15:

| Measure | Value |
|---|---|
| Publications integrated | 10 |
| Entities / mentions / relations | 2,907 / 7,897 / 83 |
| Unique persisted claims | 880 |
| Cumulative accepted-claim counter | 885 |
| Cross-paper entities | 222 |
| Embedded passages | 2,857 (2,638 sentences + 219 claim spans) |
| Claims eligible for semantic coverage / covered | 574 / 559 |
| Pending embeddings | 0 |
| Claim extraction | 947/947 chunks, 10/10 runs `COMPLETE`, 0 failed |
| SQLite `integrity_check` | ok |

The 5-row gap between the counter and the table is expected and documented: the counter tallies
accepted extraction objects, while a statement accepted twice from overlapping chunks is one
content-addressed row with two spans. Claims carry two extraction-model labels
(`qwen3:4b-instruct`, `qwen3:4b-instruct-2507-q4_K_M`) because the worker's model changed; the
provenance is therefore not uniform across the corpus.

The three most recently integrated papers contributed 69 unique claims. The worker processed
their remaining 132 chunks in about 21.5 minutes (~9.8 s per chunk including skips and indexing).
These numbers describe the graph's size; they are not evidence of answer quality or of
scientific reasoning accuracy.

The graph these figures describe is not published. Nothing in this repository depends on it:
`kg.py` creates an empty graph on first use and fills it by ingestion.

Not implemented: multi-user access, authentication, distributed workers, a vector database,
relation learning beyond cue phrases, and any evaluation showing that more knowledge improves
answer quality (see Known Limitations).

## Testing

```bash
python3 -m pytest tests -q                                   # everything installed
python3 -m pytest tests/test_kg_*.py -q                      # product layer only
```

Two suites share `tests/`:

- **Product** (`tests/test_kg_*.py`) — standard library plus `pytest`. Starts its own stub
  GLiNER2 and Ollama servers, writes to temporary databases, never touches
  `knowledge_graph.sqlite3`.
- **Benchmark** (everything else under `tests/`) — needs `requirements.txt` plus the Docker
  Compose stack for the tests that reach Neo4j or pgvector.

Measured on 2026-12-15 on the reference host, product suite run per file: 13 modules, **114
passed**. In a checkout without the corpus described below, 91 pass and 23 skip.

Some product tests ingest the development corpus: three canonical texts and the frozen GLiNER2
extraction baseline. Those files are held under the papers' own copyright and are
deliberately not published, so the tests that need them skip when the files are absent rather
than fail. They check:

| Module | What needs the corpus |
|---|---|
| `test_kg_v1`, `test_kg_v3` | Graph integrity, offsets, retrieval over the three admitted papers |
| `test_kg_v2` | Atomicity of a failed extraction once a paper exists |
| `test_kg_v4` | Interface pages rendered over a real graph |
| `test_kg_v10` | The evaluation/holdout boundary, which reads the frozen split registries |

To run them, place those artifacts at the paths `kg.DOCS` names; `.gitignore` lists every one.
The gate is `kg.corpus_available()`, so nothing is skipped silently once the files are present.

## Known Limitations

- **Small models misattribute.** A 4B local model produces sentences that blend two papers, or
  credit a result to the wrong method. Deterministic checks catch some of this, not all.
- **Citation validation is not entailment.** A validated reference proves the characters exist
  among the retrieved passages. It does not prove the passage supports the sentence.
- **Entity types can be wrong.** A metric may be labelled `method`; the error is stored and
  visible.
- **Relation extraction is conservative by design.** Only explicit cue phrases between two
  mentions in one sentence become edges, so recall is low (83 relations over 10 papers).
- **Claim coverage varies widely.** Coverage ranges from 6 to 536 claims per paper. Benchmark
  tables are skipped, and prose style matters more than paper length.
- **PDF layout hurts extraction.** Two-column merges, running headers and bibliography
  boundaries degrade canonical text, and downstream extraction inherits those errors.
- **More knowledge is not yet shown to help.** Adding three papers made more evidence reachable
  but did not improve the synthesised answer in the recorded comparison.
- **Gap solving is bounded, not autonomous.** `kg.py solve` defaults to at most 2 iterations and
  5 gaps, acquires only explicitly authorised ids, and relies on lexical/semantic relevance to
  decide whether a gap is addressed. Hardware-specific gaps are reported as requiring runtime
  evidence rather than resolved by an arXiv paper.
- **Solve mode in the web interface is preview-first.** The page lists gaps, classifications and
  arXiv recommendations; nothing is downloaded until you select publications and
  submit the approval form. Approved items still pass the licence, duplicate and
  protected-corpus gates. Newly integrated text is searchable immediately while claim
  extraction stays queued, and the page labels that state *Partial enrichment* until the claim
  run and semantic index complete.
- **The local model endpoint is not always reachable.** Solve mode shows the retrieval evidence,
  gaps and recommendations even when the model is unavailable, and marks the synthesis as
  unavailable instead of fabricating an answer.
- **Cloud reasoning is opt-in and per payload.** Sending retrieved passages to Ollama Cloud
  requires explicit approval of the exact payload in the interface (or its hash on the CLI);
  local is the default and there is no automatic fallback. Cloud latency, token usage and
  answer quality vary by model, and deterministic verification is unchanged.
- **Embedding index after the reading-view fix.** New chunks embed the two-column reading view;
  `semantic_evidence` accepts both the new view hash and the legacy raw-span hash so existing
  rows remain citable until re-indexed. Re-indexing a copy changes `content_sha256` for
  two-column sentences.
- **The KIVI rejection counter is inflated** by the fixed worker regression (341 recorded
  rejections for that paper); the claims themselves are unaffected.
- **Model identity across inference hosts is unestablished.** Two model names appear in the
  corpus; whether they are the same weights behind different tags is not known.
- **Historical research validation is separate.** The frozen evaluation and holdout programme is
  not product functionality and is not shipped here.
- **The interface has no authentication.** It binds `127.0.0.1` only; never expose it.

## Roadmap

Ordered by current capability gaps:

1. Entailment checking for citations beyond character existence (a second model pass or a
   trained verifier), measured against the existing deterministic checks.
2. Relation extraction with typed cues and negation scope, evaluated on a labelled sample.
3. Claim de-duplication across paraphrase, so the same finding in two papers is one statement
   with two sources.
4. Multi-model provenance: re-extract a paper under a new model into a parallel run and compare,
   instead of choosing one model per paper.
5. A retrieval-quality harness on a fixed question set, so semantic changes are measured rather
   than argued.

Gap-driven solving and interactive knowledge expansion are implemented; the first two items
remain open.

## Licensing

**No `LICENSE` file is present, and none has been chosen.** Absent one, default copyright
applies: the code is not granted for reuse. Selecting a licence is a maintainer decision. Until
it is made, treat the repository as all rights reserved.

The material in this repository has mixed provenance, and no single licence can cover all of it:

| Item | Status |
|---|---|
| Code written for this project | No licence granted; decision pending |
| `gold_set/` annotations | Authored here; same status as the code |
| OpenAlex metadata (`data/manifest.jsonl`) | OpenAlex is CC0; derived rows carry attribution in the file |
| Canonical texts, PDFs, LaTeX sources | **Not in this repository.** Under the papers' own copyright; `.gitignore` keeps them out |
| Model weights (GLiNER2, embedders) | **Not in this repository.** Downloaded at setup under their own licences |

Both layers are therefore compatible with publication as they stand: neither ships third-party
full text or weights. The benchmark layer's `src/ingest/fetch_arxiv.py` applies the same
restriction to arXiv sources.

## Repository Scope

Tracked: the engine, interface, extractor and embedder; the benchmark layer (`src/`,
`ontology.yaml`, `gold_set/`, `eval/`, `prompts/`, `docs/specs/`); both test suites; the
implementation reports; and this documentation.

Untracked by design, and listed in `.gitignore`:

- the local graph (`knowledge_graph.sqlite3`) and its backups;
- ingested PDFs and canonical texts;
- the development corpus and the frozen extraction baseline the product tests read;
- model caches and weights;
- local configuration (`kg.local.env`, `.env`);
- every historical experiment artifact.

None of it is required to read, build or test the code, and none of it is published.
