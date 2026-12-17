# KG-11 — gap-driven knowledge acquisition and bounded solving: implementation report

## 1. Configuration and safety checks

- Canonical checkout: `~/repos/knowledge_graph_rag`.
- Production data: `~/kg-data`; `kg.local.env` now sets
  `KG_LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M` (previously `qwen3:4b-instruct`),
  the existing private Ollama endpoint and `KG_DATA_DIR=~/kg-data`.
- Ambient shell has `KG_DATA_DIR=~/migration-incoming/p-canon-v1-audit`
  (the archived audit tree). The precedence rule keeps the environment over `kg.local.env`,
  so `python3 kg.py config` reports the override under `ambient_overrides` and every command
  prints `CONFIG_WARNING` to stderr; runs for this milestone explicitly used
  `KG_DATA_DIR=~/kg-data`.
- `protected_arxiv_ids()` now requires all four registries. With a missing/unreadable/invalid
  registry it returns `(frozenset(), False)` and `is_protected()` refuses every id. On
  `~/kg-data` it loads **53 protected ids**, including both blind holdouts
  (`2305.14314`, `2305.10601`).
- Production graph was not modified: `sha256 7d9d593c…`, 10 papers, 880 claims, 2,857
  embeddings, `integrity_check ok` before and after all work.

## 2. What changed in `kg.py`

| Area | Change |
|---|---|
| Config | `config_report()` + `kg.py config`; ambient override reporting; no graph open for `config`. |
| Boundary | Incomplete protected registries fail closed; malformed JSON registry is treated as missing. |
| Column reading view | `split_columns()` falls back to the document gutter or per-line widest gap when a short span has too few gutter votes; graph, claim, semantic and appendix evidence now carry the `columns` view when needed. |
| Semantic indexing | `semantic_targets()` judges whitespace on the reading view (not raw `-layout` columns) and returns `embed_text`; the stored hash is of that reading view. `semantic_evidence()` accepts either the reading-view hash or the legacy raw-span hash, so old rows stay citable until re-indexed. |
| Calculations | `auto_calculations()` accepts `4B model`, `4 billion parameters`, `4B-parameter language model`; weight storage `parameters * bits / 8`; generic KV cache `2 * batch * seq * layers * kv_heads * head_dim * bytes_per_element`, with MHA/GQA/MQA from `num_kv_heads`, explicit assumptions for batch 1 / unstated widths, and COMPUTED-only labels. No architecture values are invented. |
| Gaps | `identify_gaps()` derives ≤5 gaps from synthesis missing, term/coverage gaps, plan missing, limitations and conflicts; classifies `existing_evidence_not_retrieved`, `insufficient_evidence_in_graph`, `unresolved_model_reasoning`, `required_external_information`, `unknown`; carries subquestion, why, retrieval query, literature query, evidence required and status. |
| Loop | `solve()` — bounded iterations/gaps/acquired-publications/model-calls/deadline; graph search first; literature discovery only for gaps not closed; acquisition only for explicit `--acquire-id`; re-reason once after integration; explicit stop reasons. |
| Discovery | Per-gap query generation strips hardware model numbers/generic words; reuses `discover()`, `rank_publications()`, `search_publications()`, `classify_publication()`; protected ids are never ranked/acquired; licence gate untouched. |

## 3. Retrieval failure diagnosis and minimal fix

KG-11A observed KIVI/PagedAttention in the graph but not usable in the answer. Two causes were
reproduced:

1. **Raw whitespace filter dropped two-column sentences from the semantic index.** In KIVI,
   188 of 244 eligible body sentences were skipped, including the core method sentence
   (`ARXIV:2402.02750:6258-6592`, "…tuning-free 2bit KV cache quantization algorithm named
   KIVI"), the 2.6× memory claim and the 4× batch-size claim. In PagedAttention, 345 of 419
   were skipped, including block-table/CPU-swap and paged-KV mechanism sentences.
   `semantic_targets()` now measures whitespace after `split_columns()` and embeds the reading
   view. On a Stage C copy, semantic targets rose from 0 to 516 and indexing produced 516 new
   vectors (33 batches; 36.9 s) without touching canonical text or old rows.
2. **Short merged-column spans kept the wrong break** (or no break) because a 2–3 line span
   usually has only one gutter vote near the right column's wrap gap. `split_columns()` now
   trusts a short span only when its band is consistent; otherwise it uses the document gutter
   and splits each line at the widest gap. This is what makes KIVI's `6258-6592` render as
   readable text while offsets remain canonical.

No KIVI/PagedAttention/acceptance question terms were added to retrieval code. Explicit
retrieval checks after the fix returned KIVI's 2-bit sentence and PagedAttention block-table
passages with `view="columns"`.

## 4. Practical acceptance (separate copy of Stage C)

Copy: `/tmp/kg11/stageC_kg11_acquire3.sqlite3` from the Stage C backup
(`knowledge_graph-stageC-20261215-201804.sqlite3`), paths rewritten to data-relative
`ingested_canonical_text/<file>`. Production graph untouched.

Model: `qwen3:4b-instruct-2507-q4_K_M` at the existing Windows Ollama endpoint; semantic
retrieval enabled (`BAAI/bge-small-en-v1.5`, floor 0.65). Local GLiNER2 CPU server at
`127.0.0.1:8001` for actual ingestion.

Question: *Develop an evidence-grounded strategy for running a 4B language model with the
longest practical context window on an NVIDIA RTX 3050 with 6 GB VRAM and 16 GB system RAM.*

### 4.1 Acquisition

Operator-authorised acquisition: `2412.06198` (SparseAccelerate, CC-BY 4.0), limit 1.
Result: `integrated`, 11 pages, 24 chunks, **275 mentions**, **2 relations**, **126 new
embeddings**, 0 rejected spans. A later acquisition of `2603.09023` (CC-BY 4.0) on another copy
gave 15 pages, 44 chunks, 401 mentions, 1 relation, 313 embeddings, 0 rejected. No production
graph was modified by either.

### 4.2 Initial vs revised answer (same question, same graph copy after acquisition)

`kg.solve` initial run (before acquisition):
- status `OK`; 9 findings, 2 flagged, 7 valid citations, 1 invalid citation.
- 31 evidence passages; relevant KIVI/PagedAttention entries present; missing list:
  - empirical data on 4B model performance with 6 GB VRAM and specific context lengths
  - real-world benchmarks for quantization and offloading on RTX 3050
  - detailed memory usage profiles of language models during inference
  - performance degradation at extended context lengths
  - support for large context windows in existing frameworks on consumer GPUs
- Answer included GPTQ/OPT-175B latency, FlashAttention context extension, truncation practice,
  vLLM prompt distribution, and memory measurement caveat. It did **not** claim a measured 4B/6 GB
  context length.

Revised run after acquisition (4 model calls total including re-reason; 239.8 s):
- status `OK`; 6 findings, **0 flagged**, 6 valid citations, 0 invalid.
- The 31 final evidence passages on the single-acquisition copy include `ARXIV:2412.06198`
  (SparseAccelerate); the other-copy run with both acquisitions included `ARXIV:2603.09023`
  (Missing Memory Hierarchy) as well. On the single-acquisition copy the model synthesis cited
  KIVI 2-bit/4-bit accuracy rows
  (`ARXIV:2402.02750:61782-61832`, `...:62234-62284`), GPTQ quantization claims and
  FlashAttention context claims, and **did not** cite the newly acquired paper in its final
  finding text on this run. The acquired paper was retrieved into the evidence pool
  (`ARXIV:2412.06198:5509-5777`, `:29134-29256`), showing knowledge integration but not a
  guaranteed better answer.
- Remaining limitations reported after the loop:
  - empirical data on maximum sequence length for 4B models on RTX 3050;
  - performance evaluation of FlashAttention-2 or GPTQ at 2-bit on RTX 3050;
  - memory overhead of 2-bit quantization on 6 GB VRAM (external requirement);
  - validation of truncation strategy for long context inputs on 4B models.
- Honest conclusion in the output: no passage establishes a numeric 4B/6 GB context limit;
  hardware/implementation gaps remain unresolved or not evaluable from papers.
- On the separate two-acquisition copy (`2603.09023` + `2412.06198`), the revised answer did
  cite `ARXIV:2412.06198:29134-29256` ("GPU memory usage increases as context length grows
  across all methods") and `ARXIV:2603.09023:84077-84193` ("each token in context requires KV
  cache memory"), plus KIVI's 2-bit/4-bit accuracy table — better evidence support, 0 flagged
  findings, but no numeric 4B/6 GB limit.

### 4.3 Explicit KIVI / PagedAttention / offloading checks (after fix)

- Query `KIVI 2bit KV cache quantization` retrieved `ARXIV:2402.02750:6258-6592` (KIVI
  tuning-free 2bit KV cache quantization algorithm), `:70166-70383` (plug-and-play, per-channel),
  `:69628-69877` (per-channel recipe), and 2-bit accuracy claim rows.
- Query `PagedAttention block-based cache management` retrieved
  `ARXIV:2309.06180:42123-42412` (KV cache manager / PagedAttention design),
  `:53292-53621` (logical blocks) and `:84436-84674` (single KV cache manager).
- Query `CPU GPU swapping offloading KV cache` retrieved
  `ARXIV:2309.06180:50676-50955` (physical KV blocks on CPU RAM for swapping) and
  `:77377-77804` (swap space bounded by GPU KV-cache allocation).

These are retrieval results; they do not establish engine support on the RTX 3050 or measured
memory.

### 4.4 Different in-corpus question (non-GPU)

Question: *Compare FlashAttention and FlashAttention-2 for efficient attention on long
sequences.* Run on the same copy with `solve` (preview). Result: 2 model calls, 5 gaps,
stop `same_gaps_repeated`; 3 gaps classified `required_external_information`
(hardware/benchmark conditions) and 2 `unresolved_model_reasoning`; candidates came from
FlashAttention/FlashAttention-2 and included the relevant gap passages. This verifies the gap
logic is not GPU-question-specific.

## 5. Regression verification

Executed after the last code edit:

- `KG_DATA_DIR=~/kg-data python3 -m pytest tests/test_kg_v11_solving.py -q`
  → **9 passed**.
- `KG_DATA_DIR=~/kg-data python3 -m pytest tests/test_kg_*.py -q`
  → **125 passed** on the run before the final doc/report edits; the focused
  `tests/test_kg_v11_solving.py` run after the last code edit → **9 passed** (all product
  tests; benchmark layer not run).
- `python3 -m py_compile kg.py ui.py gliner_server.py` → OK.
- Production graph recheck: `sha256 7d9d593c…`, 10 papers / 880 claims / 2,857 embeddings,
  `integrity_check ok`.

New focused tests in `tests/test_kg_v11_solving.py` cover: config override reporting and
incomplete-registry fail-closed; short two-column view; reading-view semantic hash; 4B/weight/KV
calculations (including MQA/GQA and missing-architecture refusal); bounded/classified gaps and
evidence-only resolution; external hardware gap classification; bounded solve with no
acquisition; protected/licence refusal in acquisition; and two-column retrieval reachability.

## 6. Known limitations

- `kg.py solve` remains a bounded loop (2 iterations/5 gaps/20 calls by default), not an
  autonomous agent. It does not prove entailment; `_gap_addressed` is lexical/semantic relevance
  plus canonical-offset validation.
- arXiv search is AND-joined and noisy; candidate lists are reading order, not quality.
- Hardware/runtime gaps are reported as `required_external_information` / `cannot_be_evaluated`;
  papers cannot establish inference-engine support or RTX 3050 measurements.
- Two-column extraction remains a reading-view heuristic; merged table/figure lines still
  produce unusable spans, reflected in quality issues.
- Re-indexing a graph copy changes `content_sha256` for two-column sentences from raw-span hash
  to reading-view hash. Retrieval accepts both; a production re-index is an operator decision.
- Ambient `KG_DATA_DIR` still overrides `kg.local.env` (by design); it is now reported explicitly
  by `kg.py config` and on every CLI run. No production graph was migrated or modified.
- The production semantic index was not re-indexed; only test copies were re-indexed. Production
  retrieval reads existing rows because the legacy raw-span hash is still accepted.
- The 4B model's prose synthesis remains variable; verification flags numbers/subjects but
  cannot prove scientific validity.
- An explicit `--acquire-id` fetches the requested arXiv id through the existing
  `integrate_batch` path (licence gate included); preview never writes.

## 7. Usage

```bash
# configuration / boundary check
python3 kg.py config

# bounded preview (read-only; discovers candidates, acquires nothing)
python3 kg.py solve "Develop an evidence-grounded strategy for running a 4B model on an RTX 3050 with 6 GB VRAM and 16 GB RAM" --iterations 2 --gaps 5

# explicit bounded acquisition on a test graph only
python3 kg.py solve "..." --acquire-id 2412.06198 --acquire 1

# existing reasoning with deterministic weight/KV calculations
python3 kg.py reason "Estimate the weight storage of a 4B-parameter model at 4-bit"
```

Defaults/limits: 2 iterations, 5 gaps, 3 acquired publications, 20 model calls, 600 s. Stop
reasons: `iterations_exhausted`, `model_calls_budget`, `deadline`, `gaps_addressed`,
`same_gaps_repeated`, `no_relevant_evidence`, `budget`.
