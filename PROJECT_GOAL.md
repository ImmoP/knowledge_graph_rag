# PROJECT GOAL — FOUNDATIONAL_AI_V5

> Status note (2026-12-15): the objective, the success criterion and the preserved boundaries
> below are unchanged. KG-01…KG-10 are implemented; the product is packaged for release as
> v0.1.0 (portable configuration, startup scripts, README, `docs/`). The verified production
> baseline is recorded in the README's *Current Implementation Status*. This note adds status,
> it does not restate or revise the goal.

## Purpose

Build a continuously growing scientific knowledge system: papers are incrementally
integrated into a persistent knowledge graph, linked to knowledge already present, and
made available for evidence-grounded retrieval and scientific reasoning.

Model weights must not need retraining when new papers are added. NER optimisation is not
the primary objective; it is a means to entity mentions with exact source offsets.

## Primary success criterion

The operator can continuously integrate new scientific papers into a persistent knowledge
system and retrieve, combine and reason over the accumulated knowledge with traceable
source evidence. Success is working practice, not exhaustive component evaluation.

## Delivered functionality (KG-01 + KG-02 + KG-03 + KG-04)

`kg.py` is the product. Two ingestion paths share one schema and one code path into the
graph:

- `python3 kg.py ingest R030 X001 X002` — the three frozen baseline papers, from their
  existing canonical texts and pre-existing extractions.
- `python3 kg.py ingest-pdf /path/to/paper.pdf` — any previously unseen PDF, automatically:
  PDF SHA-256 identity and duplicate refusal → canonical text (pdftotext `-layout`, tesseract
  OCR fallback) → 384/64/320 word-token chunks → the frozen GLiNER2 HTTP endpoint → strict
  offset validation against chunk and canonical text → conservative entity resolution →
  cue-grounded relations → one transaction. No labels, candidate files or retraining are
  needed, and no model weights change.

Retrieval and answering (`KG-03`) extend the same database, no new architecture:

- `python3 kg.py ask "<question>"` — bounded hybrid retrieval (graph seeds and traversal
  plus FTS5 over canonical chunks, sentences, mention surfaces and relation evidence),
  fused, deduplicated, cut to a configurable character budget, then one local model call.
  Every citation `[PAPER:START-END]` is validated against the retrieved spans; unverifiable
  ones are replaced and counted. Answers are split into ANSWER / INFERENCES / MISSING
  EVIDENCE, passages are framed as untrusted data, and no evidence means no model call.
- `search-text` — FTS5 search over canonical passages with exact offsets.
- `retrieve` — the evidence a question would use, without the model.

The full-text index is maintained inside the ingestion transaction, so a new paper is
searchable immediately and no paper is ever re-indexed for another.

Read paths: `papers`, `stats`, `search`, `papers-for`, `cross-paper`, `neighbors`, `paths`,
`evidence`, `ask`, `retrieve`, `search-text`. See `README.md`.

`ui.py` (`KG-04`) is the operable surface over exactly that engine — no second backend, no
new schema, no new dependency, standard library `http.server` only, bound to `127.0.0.1`:

- Upload → `kg.ingest_pdf()` under one writer lock and one transaction; PDF/%PDF- header/size
  validated before any work; duplicate PDF or text reported, nothing written; failure reported
  with the graph unchanged.
- Library, graph statistics, entity search with connected-entity exploration, and questions
  answered by `kg.answer()`.
- Every citation links to its evidence card: paper id, title, exact passage, canonical
  character offsets, plus whether the reference validated. The page states that a validated
  reference is not verified scientific support, and an answer with no retrieved evidence is
  shown as insufficient evidence with no model call.
- Service panel for GLiNER2, Ollama and the SQLite file with the exact failure detail.
`KG_01_IMPLEMENTATION_REPORT.md`, `KG_02_INGESTION_REPORT.md` and
`KG_03_RETRIEVAL_REPORT.md` record executed results.

## Acceptance criteria (KG-01 stage)

1. A persistent graph stores papers, entity mentions, canonical entities, typed relations,
   and every assertion carries its source document plus exact character offsets.
2. Sequential ingestion of R030, X001, X002 into one database, preserving prior knowledge.
3. Stable document and entity identifiers; re-ingesting a document creates no duplicate
   paper, mention, relation or evidence record.
4. Conservative entity resolution: identical normalised surface with identical type only;
   ambiguous surfaces stay separate.
5. Relations come from explicit cue phrases between two mentions in the same sentence,
   never from bare co-occurrence. Extracted relations are recorded as unverified
   assertions, not established facts.
6. A CLI answers: papers, entity search, connected entities, papers for an entity,
   evidence with original offsets, graph statistics, cross-paper entities.
7. State survives process restart.

## KG-04 acceptance (executed)

On a **copy** of the production graph (`/tmp/kg04/work.sqlite3`, repository graph left
byte-identical, sha256 `0349e6b0…`): interface started on `127.0.0.1:8799`; three papers
listed; `/tmp/kto.pdf` uploaded through the form and integrated by the **real** GLiNER2
server in 8.6 s (`ARXIV:2402.01306`, 432 mentions, 7 relations, 49 chunks, 0 rejected);
statistics moved 3→4 papers, 3453→3885 mentions, 21→28 relations; the KTO/DPO question was
answered by the real local model with 6 validated and 0 unverified citations, all 20 evidence
cards verified verbatim against canonical text; re-upload returned `DUPLICATE_PDF` with
unchanged statistics; a fresh process showed the paper and all counts persisted. Failure
paths: three concurrent uploads committed cleanly (`quick_check` ok); an unreachable GLiNER2
returned 502 with the pinned restart command and unchanged counts; an unreachable LLM returned
503 and still displayed the retrieved evidence; a non-PDF, a `.txt` and a PDF-less file were
rejected with 400; the "boiling point of benzene" question returned insufficient evidence
without a model call. See `KG_04_INTERFACE_REPORT.md`.

## KG-07 — continuous knowledge processing (implemented, acceptance executed on a copy)

Semantic enrichment is now a background stage of normal usage, not a separate command an
operator has to remember:

- **Ingestion no longer blocks on claims.** `ingest_pdf` integrates and indexes the paper in
  one transaction and returns; it writes the paper's `claim_runs` row as `PENDING`. A paper is
  searchable and answerable before any claim exists.
- **One persistent queue, no new infrastructure.** `claim_runs` — which already held the
  finished chunk indices — is the queue: `PENDING`, `RUNNING`, `PAUSED`, `COMPLETE`, `FAILED`.
  One worker (`python3 kg.py claims-run`) claims a row with a conditional `UPDATE`, so a
  duplicate job cannot exist; a `COMPLETE` paper is never selected or requeued.
- **Resume is the same chunk log.** A chunk's claims and its index in `done` commit together,
  so an interrupt, a pause or a crash resumes at the first unfinished chunk and nothing is
  asked twice. Only a `RUNNING` row whose owning pid is gone is reclaimed.
- **Bounded failure.** Three attempts with backoff, then `FAILED` with the reason. The paper,
  its graph rows, its full-text rows and its earlier claims are untouched.
- **One generation at a time on this host.** A per-chunk file lock keeps an extraction call
  and an interactive question from overlapping; the worker yields to a waiting question, the
  question waits for at most the chunk already in flight. No model download, no training.
- **Operable surface.** `claims-queue`, `claims-run`, `claims-pause`, `claims-resume`,
  `claims-retry`, `claim-runs`, `migrate`, `backup`; the interface shows each paper's intake
  and extraction state, chunks, claims, rejects, last error and the corpus-wide progress, with
  the same actions.
- **Additive migration.** New tables plus three columns on `claim_runs`; every pre-existing
  table digest is unchanged by the migration, and read commands plus `backup` never migrate.
  Executed results, timings and limits: `KG_07_CONTINUOUS_PROCESSING_REPORT.md`.

## KG-08 — incremental semantic retrieval (implemented, acceptance executed on a copy)

Lexical retrieval answers an unrelated question from the words it shares with a paper; a
paraphrase shares few. A persistent embedding index adds a second ranking without a new
architecture, a new server or a re-extraction:

- **Model.** `BAAI/bge-small-en-v1.5` (33M params, 384 dimensions, CPU) in `embed.py`, a child
  process of `kg.py` with a stdlib JSON line protocol. The corpus' own inference host serves
  no embeddings (its Ollama answers `This server does not support embeddings`), so the model
  is resolved from the local Hugging Face cache, offline, and never downloaded by `kg.py`.
  `KG_EMBED_PYTHON` selects the interpreter that has torch; `kg.py` stays standard-library only.
- **Index.** `embeddings(source_type, source_id, paper_id, start, end, model, dim,
  content_sha256, vector, created_at)`, one row per statement: body sentences plus claim spans
  that are not a sentence. Not mentions, not relations. Vectors are float32 blobs in the graph
  file; similarity is a full scan (~0.1–0.4 s over 2,449 vectors), which is why there is no
  vector database. The model identity carries its cached revision and a query filters on
  exactly one.
- **Incremental.** A target is current when the same model holds the same text hash at the same
  span. A second pass embeds nothing and does not load the model; a new paper or claim is
  embedded without a rebuild; each batch of 16 commits before the next is requested, so a
  killed pass resumes at the first missing passage. Re-integration drops a paper's vectors in
  its own transaction. The worker embeds the paper it just extracted.
- **Retrieval.** bm25 and cosine are fused by reciprocal rank; the fused list, claims, the
  graph ranking, per-entity rankings and the semantic ranking share the context budget by the
  existing weighted allocation, with the existing span deduplication and a per-paper cap on
  the semantic candidates so one paper cannot take every slot. `--no-semantic` and an
  absent index give exactly the pre-KG-08 ranking. Every passage records `via` = graph, text,
  semantic or combined.
- **Not evidence of truth.** Cosine is a retrieval signal. The floor (0.65) was measured on
  this corpus: on-topic questions peak at 0.74–0.87, off-topic ones at 0.54–0.63, so "boiling
  point of benzene" produces no semantic candidates. Citations, claim status and the
  claim-level checks are unchanged.
- **Executed results** on copies (repository graph byte-identical, `sha256 d9fe370d…`):
  2,449 vectors (2,252 sentences, 197 non-sentence claim spans), 7/7 papers, 499 of 507 body
  claims searchable — the 8 exceptions are benchmark table rows — index 118.8 s cold and
  2.0 s warm, 0.1–0.4 s per semantic query, 325 MB embedder RSS, 7.6 MB of index. Every vector
  hash and every claim offset re-verified against canonical text, `integrity_check` ok, and
  claims/spans/mentions/relations/entities digests and the FTS table identical to production;
  migration adds a table and 0 rows to any pre-existing table. Eleven questions in both modes
  (36 vs 30 validated citations, 2 vs 0 unverified; the KTO question answered only with
  semantic retrieval, the benzene question insufficient in both). Interruption and resume,
  new-paper indexing without a rebuild, and a second pass that embeds nothing were executed.
  `KG_08_SEMANTIC_RETRIEVAL_REPORT.md`.

## KG-09 — bounded scientific problem solving (functionally implemented and tested; not scientifically validated)

The system answers a complex question by decomposing it, retrieving evidence per part under a
reserved share of the budget, checking the evidence against the canonical text, synthesising
labelled findings, and verifying them deterministically. It is a pipeline over the existing
`retrieve()` and the existing local model, not a longer prompt:

- **Planning** (`kg.py reason`, one bounded call): objective, requirements, constraints,
  variables, subquestions (≤4), missing information. A malformed or unreachable plan falls
  back to a deterministic split on the question's own conjunctions, and the plan's source is
  recorded.
- **Evidence** (`reason_evidence`): each subquestion reuses the KG-03/KG-08 hybrid retrieval
  with its own reserved share, one shared deduplicated pool, at most one targeted refinement
  round, and appendix passages after the References heading admitted and labelled — which
  addresses the observed over-exclusion without changing the production retrieval boundary.
- **Evidence quality** (`quality_check`, `sanitize_claim`): offset equality against the
  canonical text, bibliography spans refused, and persisted claim fields kept only where the
  quoted sentence states them. The stored claims and their provenance are untouched.
- **Synthesis** (second bounded call): `DIRECT`, `DERIVED`, `ASSUMPTION`, `HYPOTHESIS`,
  conflicts, missing evidence, answer. A derived conclusion cites each premise and names what
  each paper contributes; a comparison of two papers is never presented as one paper's
  result.
- **Verification** (`verify_reasoning`): citation existence, a multi-paper `DIRECT` statement
  re-labelled `DERIVED`, single-premise derivations flagged, numbers and subjects checked
  against the cited premises, names absent from the corpus reported. A pass is a deterministic
  check, not scientific correctness; the interface says so.
- **Deterministic computation** (`safe_eval`, `auto_calculations`): arithmetic from an AST
  whitelist, weight storage from a parameter count and bit widths stated in the question,
  every result labelled `COMPUTED` with its inputs and assumption, never mixed with published
  numbers.
- **Bounds:** ≤4 subquestions, 1 refinement, 2 model calls, one 300 s deadline, one shared
  generation lock, `ask` unchanged for factual questions, insufficient evidence preserved.

Acceptance on a copy of the production graph (repository graph byte-identical,
`sha256 e10ba9b6…`, counts and `integrity_check` unchanged) covered Q1–Q8 in both modes; the
executed results, latencies, model calls, the measured bibliography/appendix over-exclusion and
the concrete 4B-model limitation are in `KG_09_REASONING_REPORT.md`. `README.md` carries the
operator commands.

## KG-10 — local CPU GLiNER2 extractor (activated)

The frozen extractor now runs on this host instead of the RTX 3050, with no change to the
extraction contract or the graph:

- **Same model, same contract.** `fastino/gliner2.5-base-v1` @ `54785d51…`, the four frozen
  labels, internal threshold 0.5, post-filter floor 0.75, `{"text"}` → `{"entities": …}` with
  local Python character offsets. `kg.py` still re-validates every span against chunk and
  canonical text; `rejected_spans` stayed 0.
- **One file, one process.** `gliner_server.py` is the serving process (standard library
  `http.server`, torch imported only at model load), bound to `127.0.0.1:8001`, CPU, two
  inference threads. Its runtime is an isolated venv outside the repository; `kg.py`, `ui.py`
  and the BGE embedding environment are untouched.
- **Default endpoint is local.** `GLINER_ENDPOINT` is `KG_GLINER_URL` or
  `http://127.0.0.1:8001/extract`; another host stays an explicit fallback
  (`export KG_GLINER_URL=<that host>:8001/extract`). `provenance.endpoint` records
  which one extracted each paper.
- **Measured on this MacBook Air** (i5, 8 GB): 17 s model load, 1.1–1.3 GB RSS, 1.7–2.7 s per
  384-word chunk warm, no swap growth across repeated inference, and 136/136 identical
  span/type pairs against the frozen GPU results on a 15-chunk stratified sample (200 further
  chunks: 2,247/2,247), confidences within 2.6e-6. End-to-end ingestion of a 10-page PDF took
  61 s (20 chunks) and 74 s through the interface (22 chunks), claims left `PENDING` for
  Ollama. Full measurements: `KG_10_LOCAL_GLINER_REPORT.md`.

## KG-10 — automatic scientific literature acquisition (implemented, acceptance executed on a copy)

The system now discovers, selects and integrates publications without the operator downloading
each PDF by hand. Discovery is arXiv only — one Atom API, ≥3 s between calls, a bounded page
(40) and a bounded batch (10 per run, 5 from the interface) — and everything after the download
is the existing `ingest_pdf()` path, so no second pipeline, schema or service exists.

- **Discovery and ranking.** Topic terms are AND-joined; the score combines abstract cosine from
  the existing BGE runtime with lexical overlap, and the interface says the score orders reading
  and is not a quality measure.
- **Duplicate and version detection.** arXiv id mapped to `papers.paper_id` or to the arXiv stamp
  in the canonical text; the same version is `duplicate`, a different version is recorded as a
  version difference and never overwrites the integrated paper.
- **Licence gate.** The abs page's licence is read: CC terms allow download except no-derivatives
  (the stored canonical text is a derivative), arXiv's non-exclusive distribution licence and an
  unstated licence are refused unless the operator explicitly overrides.
- **Persistent status.** One additive `acquisitions` table holds discovered / selected /
  downloaded / integrated / duplicate / failed with score, licence, DOI, PDF hash and the reason;
  a failure is retryable and never touches an existing paper.
- **Incremental indexing.** The paper is full-text indexed in the integration transaction and
  embedded by the existing semantic indexer; claims stay queued for the worker, so new
  publications are searchable and retrievable with Ollama offline.
- **Protected publications.** Frozen evaluation and holdout ids are read from the audit
  registries and refused at selection and integration; X003/X004 were not accessed.
- **Acceptance** on `/tmp/kg10/work.sqlite3` (production graph byte-identical,
  `sha256 e10ba9b6…`): 20 real arXiv hits ranked; three CC-BY papers integrated (PagedAttention
  / vLLM 2309.06180, KIVI 2402.02750, GPTQ 2210.17323) by the real local GLiNER2 with 0 rejected
  spans, 1,573 mentions, 11 relations, 3,382 FTS rows and 386 vectors; the non-exclusive-licence
  AWQ refused; a duplicate re-acquire and a `kill -9` mid-ingestion both recovered; row digests
  of the seven pre-existing papers identical before and after. The before/after reasoning
  question ran on both copies with the local 4B model: more evidence was reachable afterwards
  (KIVI, PagedAttention, GPTQ) but the synthesised answer did not improve and was partly
  unsupported (5 findings flagged) — reported as such rather than claimed as a quality gain.
  `KG_10_ACQUISITION_REPORT.md`.

## KG-11 — gap-driven knowledge acquisition and bounded solving (implemented)

`kg.py solve` connects the existing components into one bounded loop: `reason()` produces an
initial result; at most five actionable gaps are derived from its plan/synthesis missing lists,
deterministic term/coverage checks and conflicts, each classified as existing evidence not
retrieved, insufficient evidence in the graph, unresolved model reasoning, required external
implementation/hardware information (e.g. a named GPU or VRAM figure), or unknown. Each gap is
searched against the existing graph first; only gaps that search does not close go to targeted
arXiv discovery, and acquisition happens only for ids explicitly authorised by the operator.
After integration, reasoning re-runs on the same question and the result reports which gaps
were addressed, remain unresolved or cannot be evaluated. Defaults: 2 iterations, 5 gaps, 3
acquired publications, 20 model calls, 600 s. Preview (`solve` without `--acquire-id`) is
read-only: it reports candidates and acquires nothing.

Supporting changes: `kg.py config` prints resolved settings, ambient overrides and boundary
state; an incomplete protected registry set fails closed; `auto_calculations()` now parses
`4B`/`4 billion parameters`/`4B-parameter language model` and adds theoretical weight and
generic uniform-layer KV-cache storage (MHA/GQA/MQA via `num_kv_heads`, with explicit
assumptions and COMPUTED labels); the two-column reading view and semantic target filter now
index and quote merged-column sentences instead of discarding them under the raw whitespace
filter; canonical offsets and provenance remain unchanged. Detailed results, before/after
outputs and limitations are in `KG_11_IMPLEMENTATION_REPORT.md`.

## Verified production baseline (2026-12-15, read-only)

10 publications; 2,907 entities; 7,897 mentions; 83 relations; 880 unique persisted claims
against a cumulative accepted-claim counter of 885; 222 cross-paper entities; 2,857 embedded
passages (2,638 sentences, 219 claim spans); 559 of 574 eligible body claims semantically
covered; 0 pending embeddings; 947/947 chunks and 10/10 claim runs `COMPLETE`, 0 failed;
`integrity_check` ok. The three most recently integrated papers contributed 69 unique claims;
the corrected worker processed their remaining 132 chunks in ~21.5 min (~9.8 s/chunk).

These are operational measurements of graph size, not evidence of scientific reasoning
accuracy. The production graph was not modified to produce them.

## Preserved boundaries

Existing experimental artifacts, authorisation records and safety boundaries are not
modified. No new NER training, no fine-tuning, no annotation campaign, no holdout
evaluation, no X003/X004 access, and no automatic cloud requests or disclosure; optional cloud
reasoning (KG-14) transmits only an explicitly approved synthesis payload, and no governance
changes.

## Release packaging (v0.1.0)

Product work only; no new capability:

- Configuration is portable (`KG_LLM_URL`, `KG_LLM_MODEL`, `KG_GLINER_URL`, `KG_GLINER_PYTHON`,
  `GLINER_MODEL_DIR`, `KG_EMBED_PYTHON`, `KG_EMBED_THREADS`, `KG_DATA_DIR`, `KG_LLM_TIMEOUT`),
  read from an ignored `kg.local.env` with a documented example; CLI flags still win.
- Startup is `scripts/start-gliner.sh`, `scripts/start-worker.sh`, `scripts/start-ui.sh`.
- Documentation is `README.md`, `docs/ARCHITECTURE.md`, `docs/QUICKSTART.md`.
- The worker model-provenance fix is committed with its regression tests.

Out of scope and not done: model training or replacement, a new database, corpus
reprocessing, holdout access, a new research programme, new abstractions.

## KG-12 — interactive knowledge expansion (implemented)

The existing `kg.py solve` loop and acquisition pipeline are exposed through the web interface:

- **Solve mode.** The question mode selector has a third option, Solve. It calls `kg.solve()`
  (preview: no acquisition), and displays the original question, evidence-grounded answer,
  supporting passages with canonical offsets, identified knowledge gaps with classification and
  resolution status, recommended arXiv publications with title, abstract, relevance, licence
  and associated gap, remaining unresolved questions, and the explicit stop reason. Citation
  validation is the existing `kg.CITATION` check; invented spans are replaced with
  `[UNVERIFIED CITATION]`.
- **Explicit acquisition.** Publications are shown as checkboxes; nothing is downloaded until
  the operator submits the approval form (`/solve_acquire`). The form calls the existing
  `kg.integrate_batch(..., allow_restricted=False)`, so licence, duplicate, version and
  protected-corpus gates are unchanged. A second concurrent submission, or a second Solve while
  one is running, returns HTTP 409 instead of running twice.
- **Enrichment status.** After integration the page reports full-text index rows, semantic
  vectors, pending semantic targets, and the claim worker state (PENDING/RUNNING/COMPLETE with
  chunks and claims), distinguishing **Partial enrichment** from **Completed enrichment**.
  Claim extraction remains queued; integrated text is searchable immediately.
- **Answer again.** The acquisition result and solve page carry a form that re-runs the
  original question in Solve mode over the updated graph.

Acceptance on copies of the production graph (`/tmp/kg12/run3`, `/tmp/kg12/run4`; repository
graph byte-identical, `sha256 7d9d593c…`): Q1 (4B model on 6 GB VRAM) preview produced 5
classified gaps and 15 recommendations with nothing acquired; explicit approval integrated
CC-BY paper `2605.00519` (551 FTS rows, 171 vectors, claim run PENDING) and refused the
restricted-licence `2610.17551`; the new paper was retrievable immediately and its passages
appeared in the re-answer evidence pool. Q2 (FlashAttention vs FlashAttention-2) completed
with classified gaps and no candidates; no publication was acquired. Detailed observations,
including the limits of the local 4B model synthesis, are in `KG_12_IMPLEMENTATION_REPORT.md`.

The untracked `KG_11A_PRACTICAL_REASONING_REPORT.md` was reviewed and not committed: it
contains a private host address and local absolute paths.


## KG-14 — optional cloud reasoning (implemented, acceptance executed on a copy)

The existing `llm_chat` seam now supports an optional Ollama Cloud synthesis backend for
Reasoning and Solve while local inference remains the default and never falls back to cloud.
Retrieval, GLiNER2, embeddings, claim extraction and graph storage are unchanged.

- **Exact-payload approval.** `prepare_answer`/`prepare_reason` run local retrieval and build
  the exact synthesis messages; `synthesis_chat` sends a cloud payload only when its SHA-256 is
  approved (UI form or CLI `--approve-payload` / interactive confirmation). A different payload
  needs its own approval; an identical already-transmitted payload is replayed in-process.
- **Controls.** `KG_REASON_BACKEND`, `KG_CLOUD_LLM_URL`, `KG_CLOUD_LLM_MODEL`,
  `KG_CLOUD_LLM_API_KEY`, `KG_CLOUD_LLM_TIMEOUT`, `KG_CLOUD_LLM_MAX_CALLS`,
  `KG_CLOUD_LLM_MAX_TOKENS`; no credential in source/logs, no full document or database upload,
  call/token/time bounds, provider errors leave the graph unchanged.
- **Operator surface.** UI backend selector (Local/Cloud) with payload disclosure and approval
  for Reasoning and Solve; results display backend, model, latency and token usage.
  `KG_14_CLOUD_REASONING_REPORT.md` records the executed acceptance on a production-graph copy
  (both modes, Q1 RTX 3050 and Q2 KTO/DPO, citation validation, cancellation/error paths,
  production graph hash unchanged).
