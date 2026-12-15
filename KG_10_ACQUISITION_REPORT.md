# KG-10 — automatic scientific literature acquisition

Implementation and executed acceptance for discovery, selection, duplicate detection, bounded
download and incremental integration over the existing KG-01…KG-09 product. Nothing here is a
second pipeline: discovery feeds `ingest_pdf()`, which is the same one-transaction path a manual
upload takes, and semantic indexing is the existing `index_semantic()`.

Acceptance ran on **`/tmp/kg10/work.sqlite3`**, a SQLite-backup copy of
`knowledge_graph.sqlite3`. The production graph was not written to and is byte-identical
before and after: `sha256 e10ba9b67f1dc42960a755dccab55f4d800afa083278d41778ee0283047be676`.

## What was added

| piece | where | note |
|---|---|---|
| `acquisitions` table | `kg.py` (`ACQUIRE_SCHEMA`, additive `CREATE TABLE IF NOT EXISTS`) | one row per versionless arXiv id; status, metadata, licence, DOI, score, reason, paper id |
| arXiv client | `kg.py` (`arxiv_get`, `parse_atom`, `arxiv_details`) | Atom API, `id_list` or `search_query`, ≥3 s between calls, 429/503 retried twice then reported |
| discovery + ranking | `discover`, `discover_terms`, `rank_publications`, `search_publications` | AND-joined content terms; score = 0.6·abstract cosine (existing BGE child) + 0.4·lexical overlap |
| protected set | `protected_arxiv_ids`, `is_protected` | read from the frozen registries, never copied; blocks selection, download and integration |
| duplicate/version detection | `existing_publication`, `paper_stamps`, `classify_publication` | arXiv id → `papers.paper_id`, else the arXiv stamp in the canonical text; versions compared, never overwritten |
| licence gate | `license_state` | CC-BY / CC-BY-SA / CC-BY-NC / CC0 = allowed; CC-BY-ND / CC-BY-NC-ND = restricted (canonical text is a derivative); arXiv non-exclusive = restricted; unstated = unknown |
| download and validation | `download_pdf`, `validate_pdf` | one bounded GET; `%PDF-` header, `%%EOF` trailer, ≤80 MB |
| integration | `integrate_publication`, `integrate_batch`, `ensure_tracked` | download → validate → existing `ingest_pdf` → `index_semantic`; bounded batch, isolated failures |
| CLI | `discover`, `publications`, `select-publication`, `acquire` | see README |
| interface | `ui.py` `discovery_html`, `POST /discover` | search, inspect, select, bounded batch, status — same `kg.py` functions |
| tests | `tests/test_kg_v10_acquisition.py` | 23 tests, local Atom/PDF/GLiNER stand-ins, no network |

Status machine: `discovered → selected → downloaded → integrated`, with `duplicate` and
`failed` as terminal-but-retryable outcomes. A `downloaded` row whose process died before the
transaction commits is retried with the validated file it already has.

## Acceptance — executed

### 1. Real discovery (arXiv API, no mocks)

```
python3 kg.py --db /tmp/kg10/work.sqlite3 discover \
  "Memory-efficient transformer inference and KV-cache quantization" --limit 20
```

One API call, 20 entries stored, all new. Ranking returned, top 8 by score:

| score | id | title |
|---|---|---|
| 0.927 | 2610.10381 | ResidualQuant: KV Cache Quantization for Looped Transformers with 2-Bit Residuals |
| 0.917 | 2609.29812 | FlashLoop: Fast and Memory-Efficient Looped Transformers via Lazy Updates |
| 0.916 | 2506.04642 | TaDA: Training-free recipe for Decoding with Adaptive KV Cache Compression |
| 0.909 | 2512.24449 | PackKV: Reducing KV Cache Memory Footprint through LLM-Aware Lossy Compression |
| 0.907 | 2602.23200 | InnerQ: Hardware-Aware Tuning-Free Quantization of KV Cache for LLMs |
| 0.898 | 2507.19823 | HCAttention: Extreme KV Cache Compression |
| 0.895 | 2503.16163 | SpeCache: Speculative Key-Value Caching |
| 0.885 | 2601.01204 | XStreamVGGT: Memory-Efficient Streaming Vision Transformer |

The score is a retrieval signal. Two off-topic entries (XStreamVGGT, a vision geometry model)
still rank high because their abstracts share the topic's words; that is why selection is the
operator's step and the page states relevance ≠ quality.

A second search by explicit identifiers covered the named candidates:

```
python3 kg.py --db /tmp/kg10/work.sqlite3 discover \
  --id 2309.06180 --id 2402.02750 --id 2210.17323 --id 2306.00978 --id 2205.14135
```

### 2. Duplicate and version detection

- `2205.14135` → `duplicate`: "already integrated as ARXIV:2205.14135 v2 (matched by paper_id)".
- `papers` count stayed 7 for that operation; no row written.
- A synthetic v1 in the graph plus a v3 on arXiv classifies as `new_version` and is recorded
  as `duplicate` with the version difference in `reason` — the stored paper is untouched
  (`tests/test_kg_v10_acquisition.py::test_a_version_change_is_recorded_not_overwritten`).
- An uploaded paper integrated as `PDF:<sha>` is still found through the arXiv stamp in its
  canonical text (`test_duplicate_detection_reads_the_stamp_of_an_uploaded_pdf`).
- The interface's Select button on an integrated id now answers "already in the graph"
  (`test_selecting_an_integrated_publication_records_a_duplicate`).

### 3. Licence handling

| id | abs-page licence | outcome |
|---|---|---|
| 2309.06180 (PagedAttention/vLLM) | CC BY 4.0 | integrated |
| 2402.02750 (KIVI) | CC BY 4.0 | integrated |
| 2210.17323 (GPTQ) | CC BY 4.0 | integrated |
| 2306.00978 (AWQ) | arXiv non-exclusive distribution | **refused**, `LICENCE_RESTRICTED`, nothing downloaded |
| 2403.05527 (GEAR) | arXiv non-exclusive distribution | refused |
| 2512.24449 (PackKV) | arXiv non-exclusive distribution | refused |

The non-exclusive licence grants arXiv distribution rights, not a reuse grant, so the default
policy skips it; `acquire --allow-restricted` is the explicit operator override.

### 4. Integration of eligible publications (real PDFs, real local GLiNER)

```
python3 kg.py --db /tmp/kg10/work.sqlite3 acquire 2309.06180 2402.02750 2210.17323
```

| paper | chars | mentions | relations | FTS rows | embeddings | rejected spans | claim queue |
|---|---|---|---|---|---|---|---|
| ARXIV:2309.06180 PagedAttention | 153,056 | 733 | 5 | 1,622 | 74 | 0 | PENDING, 53 chunks |
| ARXIV:2402.02750 KIVI | 94,972 | 491 | 0 | 964 | 56 | 0 | PENDING, 40 chunks |
| ARXIV:2210.17323 GPTQ | 74,610 | 349 | 6 | 796 | 256 | 0 | PENDING, 40 chunks |

- Extraction ran on the local CPU GLiNER2 at `127.0.0.1:8001` (`provenance.endpoint`).
- Every embedding hash re-verified against the canonical text at its offsets: 756/756 match.
- Every stored PDF re-hashed against `papers.pdf_sha256`: 3/3 match.
- Lexical index built inside the integration transaction, before claims exist.
- Semantic index built immediately after integration, independent of claim extraction.
- Claim extraction left `PENDING`; it needs Ollama, which was not required for any of the above.

A further interrupted/recovered pair (`2502.15075`, `2506.04642`, both CC BY-NC-SA) was
integrated on the interrupt copy to exercise the retry path (see 6).

### 5. Retrieval of the new knowledge

```
python3 kg.py --db /tmp/kg10/work.sqlite3 retrieve \
  "How does PagedAttention reduce KV cache memory waste during LLM serving?" --budget 2600
```

11 passages, graph seeds `pagedattention [method]`, `kv cache [metric]`, `llm serving [task]`;
new-paper evidence appears from `ARXIV:2309.06180` (block tables, virtual memory) and
`ARXIV:2402.02750` (KIVI as a system-level KV-cache work).

```
python3 kg.py --db /tmp/kg10/work.sqlite3 retrieve \
  "KIVI asymmetric 2-bit quantization of the KV cache" --budget 2600
```

9 passages, including the KIVI title span, the 2-bit KV-cache claim, and the residual/grouped
value-cache sentence — lexical (`text`) and semantic (`semantic`) evidence both present.

`search-text "PagedAttention block tables"` returns the PagedAttention block-table sentences and
chunks from `ARXIV:2309.06180` alone.

### 6. Preservation and failure safety

Row-level digests of the seven pre-existing papers, compared production vs the acceptance copy
after all integration work:

| table | production | copy after | verdict |
|---|---|---|---|
| papers | 7, `59abf020…` | 7, `59abf020…` | identical |
| entities | 2,304, `a59cda51…` | 2,304, `a59cda51…` | identical |
| mentions | 6,324, `47318e2e…` | 6,324, `47318e2e…` | identical |
| relations | 72, `a145d3e5…` | 72, `a145d3e5…` | identical |
| claims | 811, `d78b48e6…` | 811, `d78b48e6…` | identical |
| claim_spans | 813, `f2c45d09…` | 813, `f2c45d09…` | identical |
| search | 21,580, `43ef7f2c…` | 21,580, `43ef7f2c…` | identical |
| embeddings | 2,449, `62545e21…` | 2,449, `62545e21…` | identical |

Failure paths, executed:

- **Restricted licence**: no `/pdf/` request issued at all; row `failed` with the reason; graph
  unchanged (`test_restricted_license_blocks_download_without_an_override`).
- **Bad download**: unreachable PDF host → `DOWNLOAD_FAILED`, row `failed`, paper count
  unchanged. A 9999.99999 id → `ARXIV_NOT_FOUND`, no graph write.
- **Truncated / non-PDF body**: `validate_pdf` refuses before ingestion.
- **Failed extraction**: GLiNER unreachable → row `failed`, papers/mentions 0, downloaded file
  kept for retry (`test_a_failed_extraction_marks_failed_and_leaves_no_partial_paper`).
- **Killed mid-ingestion** (real, `kill -9` at 40 s): graph still 10 papers, row `downloaded`,
  `integrity_check ok`, PDF retained. The next `acquire --limit 2` logged
  "reusing the validated download", integrated both papers, and left the graph consistent.
- **Concurrent/sequential batches**: the batch takes at most `--limit` publications, one at a
  time, each in its own transaction; one failure does not stop the rest.

### 7. Protected publications

`protected_arxiv_ids()` reads 53 ids from `FOUNDATIONAL_AI_100_FINAL_V2.json`,
`A6_S4A_EXCLUSION_VERIFICATION_V1.json`, `A6S4Y_EXPLORATORY_SPLIT_V1.json` and
`A6S6A_CORPUS_ACQUISITION_V1.json`. The two blind-holdout documents (`2305.14314`,
`2305.10601` = X003/X004) are in the set; `select_publication` and `integrate_batch` both refuse
them with `PROTECTED_PUBLICATION`, and discovery scores them `None` and sorts them last.
No protected document was discovered, selected, downloaded or integrated during acceptance.

### 8. Before/after reasoning test

Question, `kg.py reason`, **local** Ollama `qwen3.5:4b` on this host (the desktop host that
serves the frozen `qwen3:4b-instruct` was offline; the local runtime was restored from the
official Ollama release and the already-cached 4B model, no download of model weights):

> Develop an evidence-grounded strategy for running a 4B language model with long context
> windows on a GPU with 6 GB VRAM.

Both runs used the same code, the same model and a 900 s per-call bound (the default 180 s is
too short for a 4B model at ~5.5 tok/s on this CPU, so the first attempts failed at synthesis
and are not used as evidence).

| | before (`before.sqlite3`, 7 papers) | after (`work.sqlite3`, 10 papers) |
|---|---|---|
| plan | **model** plan, 4 subquestions | deterministic fallback, 1 subquestion |
| evidence | 23 passages | 22 passages |
| new-paper passages in the pool | 0 | 2 (KIVI 2402.02750, PagedAttention 2309.06180) |
| corpus coverage line names | flashattention, flashattention-2, gpt-style models, hutter prize, language model, ppo-based rlhf | + **gptq**, **opt-175b** |
| findings / flagged | 6 / 4 | 7 / 5 |
| status | PARTIAL | PARTIAL |

The plan differed between runs because the model produced one plan and the fallback produced
the other; that is a property of the pipeline (a malformed plan falls back), not of the corpus,
and it makes the two evidence pools only partly comparable. `retrieve` with the same budget and
no model call isolates the corpus effect:

| paper | before | after |
|---|---|---|
| ARXIV:2205.14135 FlashAttention | 6 | 6 |
| ARXIV:2307.08691 FlashAttention-2 | 3 | 3 |
| ARXIV:2305.18290 DPO | 4 | 3 |
| X002 | 9 | 6 |
| **ARXIV:2210.17323 GPTQ** | 0 | **4** |
| **ARXIV:2309.06180 PagedAttention/vLLM** | 0 | **2** |

**Newly available scientific findings.** KIVI documents tuning-free asymmetric 2-bit KV-cache
quantisation with per-channel keys and per-token values, plus a residual cache; PagedAttention
documents paged KV blocks with block tables and the resulting memory waste in serving; GPTQ
documents accurate post-training weight quantisation with OPT-175B baselines.

**Previously missing information.** Before integration the corpus had no quantisation paper
and no KV-cache paper at all: the coverage line offered only FlashAttention, DPO and dataset
material, and every statement about memory had to be inferred from attention complexity.

**Newly possible conclusions.** Two independent axes are now each evidenced: weight precision
(GPTQ) and KV-cache growth (KIVI, PagedAttention). A question about fitting a model into a
fixed VRAM budget can be decomposed into those axes and cited per axis.

**Remaining knowledge gaps.** No paper in the corpus runs a 4B model on a 6 GB card. The
after-run synthesis nevertheless assembled an unsupported claim ("DPO for preference
alignment … effective for models up to 6B" offered as a route to long context on 6 GB) and the
verifier flagged 5 findings; the deterministic coverage line still reports `VRAM` as absent
from the graph. The measured answer quality therefore did **not** improve, and this is the
honest result: more publications made more evidence reachable, not a better answer. Retrieval
selected only 2 of the 3 new papers for this phrasing (KIVI did not enter the reasoning pool,
and GPTQ only entered through the graph's entity coverage note), so discovery added the
documents but this question's retrieval did not surface most of them.

This is *more evidence available*, not *more scientific correctness*: a larger corpus can carry
a confident wrong paper just as easily, and the retrieval score is not a truth signal.

## Limits observed

- **arXiv rate-limits the API host by IP.** A burst of exploratory queries earned
  `HTTP 429` for about 20 minutes. The client now paces ≥3 s, retries 429/503 twice (20 s,
  45 s), and reports `ARXIV_UNAVAILABLE` — it never hammers. Acceptance ran after the cooldown.
- **Licence coverage is uneven.** Of the 20 topic hits, the strongest were non-exclusive-licence
  (PackKV 2512.24449, InnerQ 2602.23200, GEAR 2403.05527); the three integrated papers came from
  the named candidate set, all CC BY 4.0. A topic-only search would have had to skip its best
  hits.
- **Relevance is not quality.** Two of the twenty hits are off-topic (XStreamVGGT, a vision
  geometry model) and rank above 0.87 because their abstracts share the topic's words.
- **Version detection needs the PDF.** An arXiv-sourced paper is matched by `paper_id` or by the
  stamp on its first page, so a later version is detected. A paper whose text carries no stamp
  can only be matched by id.
- **Retrieval does not always surface the new papers.** On the before/after question KIVI did
  not enter the reasoning pool and GPTQ appeared only in the coverage note; the specific
  phrasing decides. That is an existing retrieval property, unchanged by this work.
- **Local model throughput.** ~5.5 tok/s at 4B on this CPU: one reasoning run takes 5–6 minutes
  with a 900 s per-call bound, against the default 180 s. The frozen production model
  (`qwen3:4b-instruct`) was not served by any reachable host during acceptance, so the local
  `qwen3.5:4b` was used for both runs and the comparison is like-for-like.

## Operator commands

```bash
# search (bounded; arXiv only)
python3 kg.py discover "Memory-efficient transformer inference and KV-cache quantization" --limit 20
python3 kg.py discover --keyword "KV cache" --keyword quantization
python3 kg.py discover --id 2309.06180 --id 2402.02750

# what is tracked and where it stands
python3 kg.py publications

# select, then integrate a bounded batch
python3 kg.py select-publication 2309.06180 2402.02750 2210.17323
python3 kg.py acquire --limit 3
python3 kg.py acquire 2309.06180 --allow-restricted   # explicit licence override

# interface
python3 ui.py            # Literature discovery section: search, select, integrate, status

# tests
python3 -m pytest tests/test_kg_v10_acquisition.py -q
```
