# KG-12 — Interactive knowledge expansion: implementation report

## 1. Scope and baseline

KG-11 (`e4aa859`) already implemented `kg.solve()`, gap identification/classification,
targeted arXiv discovery, explicit acquisition and the acquisition licence/duplicate/protected
gates. KG-12 exposes that loop through the existing `ui.py` interface without a second solver,
schema or service.

Files changed: `kg.py` (2 small additions), `ui.py` (Solve mode, approval flow, enrichment
status, duplicate-submission guard), `tests/test_kg_v12_ui_solve.py` (6 tests), `README.md`,
`PROJECT_GOAL.md`.

Production data was not touched: `~/kg-data/knowledge_graph.sqlite3` was `sha256 7d9d593c…`
before and after; all acceptance ran on `/tmp/kg12` copies.

## 2. Implementation

| Area | What was added |
|---|---|
| Solve mode | Third `<option value="solve">` in the existing mode selector. `_ask()` calls `kg.solve(db, question, url=kg.LLM_URL, model=kg.LLM_MODEL)` in preview mode and renders `solve_html()`. |
| Solve display | Original question; evidence-grounded answer with existing `kg.CITATION` validation and `mark_unverified`; supporting passages reconstructed from canonical text at exact offsets; knowledge gaps with category, resolution status, related subquestion, why/evidence required and graph evidence links; recommended publications with title, abstract, relevance, licence state, gap association and query; remaining unresolved questions/limitations; explicit stop reason; model-call count and latency. |
| Explicit acquisition | Recommendation cards have checkboxes. Only `/solve_acquire` with the operator's form submission acquires. It calls `kg.integrate_batch(db, selected_ids, allow_restricted=False)` — the existing pipeline with licence, duplicate/version and protected-corpus gates. No acquisition occurs during preview or page render. |
| Enrichment status | After approval the page shows the paper id, title, full-text index rows (immediately searchable), semantic vectors, pending semantic targets, and claim run state (PENDING/RUNNING/COMPLETE, done/total chunks, claims, rejects, model). **Partial enrichment** is shown until the claim run is COMPLETE and semantic targets are zero; **Completed enrichment** otherwise. Claim extraction remains queued for the worker and is not required for text retrieval. |
| Answer again | A form on both the solve result and acquisition result re-submits the original question in Solve mode against the updated graph. |
| Duplicate submission | A process-level `SOLVE_LOCK` refuses a second concurrent Solve or approval with HTTP 409 and a clear banner. `_solve_acquire` also holds `INGEST_LOCK` for the integration. |
| Service failure | When Ollama is unavailable, solve returns HTTP 503 with the existing retrieval evidence, a "Local model unavailable" banner and an explicit unresolved limitation; gaps/recommendations are empty rather than fabricated. |
| `kg.py` | `discover_for_gaps` keeps the full abstract in candidates (was truncated to 400 chars) so the UI can display it; `_solve_snapshot` records `plan_errors`/`synthesis_errors` so an unavailable model is visible. |

## 3. Acceptance (copies of production graph)

Environment: local Ollama at `127.0.0.1:11434` with `qwen3.5:4b` (downloaded local model;
4B Q4_K_M) and local CPU GLiNER2 at `127.0.0.1:8001`; `KG_LLM_TIMEOUT=900`; UI on
`127.0.0.1:8799` with `ui.py --db /tmp/kg12/run3/knowledge_graph.sqlite3`. The configured
private-network Ollama endpoint was unreachable during this run, so the copy tests
used the same model family locally; this is recorded as an environment difference, not a code
change.

### 3.1 Q1 — 4B model on 6 GB VRAM (Q1: "Develop an evidence-grounded strategy for running a 4B language model on a GPU with 6 GB VRAM.")

Preview via `POST /ask` (mode=solve) on `/tmp/kg12/run3`:

- Status PARTIAL, explicit stop reason `same_gaps_repeated`, 2 model calls, 368.6 s, 25
  supporting passages, 5 identified gaps across categories
  `required_external_information`, `unresolved_model_reasoning` (4 gaps), 15 recommended
  publications with titles, abstracts, relevance and gap links (e.g. 2608.15117 gap 1,
  2605.00519 gap 1, 2610.17551 gap 1, 2609.28250 gap 3).
- No publication was acquired: after preview the copy still had 10 papers, 880 claims,
  2,857 embeddings, 3 acquisition rows (all pre-existing `integrated`).
- The local 4B synthesis made a strong unsupported statement ("not feasible") and 5 findings
  were flagged by verification; 0 citations in the answer matched a retrieved span. The
  page showed the unverified markers and the deterministic weight calculations (2 GiB at
  4-bit, 8 GiB at 16-bit) with assumptions.

Explicit approval via `POST /solve_acquire` with `acquire=2605.00519` and
`acquire=2610.17551`:

- `2605.00519` (CC-BY 4.0): integrated through `ingest_pdf`; 276 mentions, 4 relations,
  551 full-text rows; semantic index 172 vectors; claim run PENDING 1/22 chunks after one
  worker step (1 claim, 4 rejected); page showed **Partial enrichment** and "Text evidence and
  citations from this paper are available now".
- `2610.17551` (arXiv non-exclusive licence): refused with `LICENCE_RESTRICTED`; graph
  unchanged for that id.
- A second approval of `2605.00519` returned `duplicate` and wrote nothing.
- Retrieval check after integration: `kg.retrieve` on a consumer-GPU question returned 3
  passages from the new paper (via semantic and combined, exact canonical offsets verified);
  `semantic_evidence` returned 2/8 from the new paper. `integrity_check` ok.

Re-answer via `POST /ask` (mode=solve) on the updated copy:

- 20 supporting passages, 7 evidence cards from `ARXIV:2605.00519`, 4 links to new-paper
  spans in the answer, 0 unverified answer citations; stop `same_gaps_repeated`; 5 gaps
  re-derived (one external hardware gap unchanged). The new paper's passages entered the
  evidence pool and its exact offsets are traceable; the 4B synthesis was not reliably
  better (SYNTHESIS_NOT_JSON on the re-answer), so no quality improvement is claimed.

### 3.2 Q2 — FlashAttention vs FlashAttention-2 (distinct in-corpus question)

`POST /ask` (mode=solve) on a fresh copy `/tmp/kg12/run4`:

- Status PARTIAL, stop reason `no_relevant_evidence`, 3 model calls, 528 s, 30 supporting
  passages; 5 gaps classified `existing_evidence_not_retrieved` (addressed with graph
  evidence offsets), `required_external_information` (memory bandwidth measurements,
  cannot_be_evaluated), `insufficient_evidence_in_graph`; 0 recommended publications, so no
  acquisition form was offered; nothing was acquired (10 papers, 880 claims, 2,857 embeddings,
  3 acquisition rows unchanged).

### 3.3 Citation traceability

All displayed evidence cards are reconstructed from canonical text by their exact stored
offsets. Q1/Q2 cards parsed from the rendered pages resolved to canonical text; invented or
non-retrieved spans were replaced with `[UNVERIFIED CITATION]` before display and were not
linked to an evidence card.

## 4. Regression verification

Executed after the last code edit:

- `python3 -m py_compile kg.py ui.py tests/test_kg_v12_ui_solve.py` → OK.
- `KG_DATA_DIR=~/kg-data python3 -m pytest tests/test_kg_*.py -q` → **131 passed** (all
  product tests, including the new `tests/test_kg_v12_ui_solve.py` 6 tests).
- Production graph sha256 `7d9d593c3ff5fea0699a…` before and after; copies carry no repository
  data.

New tests cover: Solve option rendering and solve result page (answer, links, unverified
citations, gaps, categories, candidates with licence/gap/abstract, stop reason, preview
banner, no acquisition call); unknown mode 400 and concurrent Solve/approval 409; explicit
approval passes only selected ids with `allow_restricted=False`, refuses empty selection,
shows partial enrichment and the re-answer form; completed enrichment state; unavailable model
returns 503 with retrieval evidence; repeated multipart fields preserved.

## 5. Limitations / honest notes

- The local 4B model often produces weak or unsupported prose on this hardware (2–6 tok/s,
  long prompt re-processing). Synthesis is not reliable enough to claim answer-quality
  improvement; KG-12 exposes evidence, gaps and recommendations, and marks unverified citations.
- arXiv discovery is AND-joined and noisy; Q1 recommendations included off-topic papers with
  high lexical/semantic overlap. Relevance is reading order, not quality.
- Licence shown before approval is the feed's licence or "not stated in the feed"; the abs page
  licence is read on approval by `select_publication`/`integrate_batch` and can change the
  outcome (as seen with `2610.17551`).
- Claim extraction of an approved paper stays PENDING until the worker runs; the page
  distinguishes partial vs completed enrichment and lets the question be answered before
  claims exist.
- The configured private-network Ollama endpoint was offline; acceptance used a local Ollama
  runtime with `qwen3.5:4b`. No repository path, IP or model name was hardcoded.
- KG-11A report was reviewed: it contains a private host address and local absolute paths; it
  remains untracked and was not committed or edited.
