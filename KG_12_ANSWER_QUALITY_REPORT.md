# KG-12 answer quality follow-up

Scope: practical answer quality on the existing corpus. No new milestone, schema, dependency,
model training or acquired publication; the production graph was not modified.

## Reproduced defects

Before changing code, `solve()` was run on graph copies with the same local model and
configuration as the first production result (`qwen3:4b-instruct-2507-q4_K_M`).

| Question | Baseline observation |
|---|---|
| 4B model on RTX 3050 / 6 GB VRAM / 16 GB RAM | KIVI absent from the 24 evidence passages; PagedAttention present only through generic fragments. 4 findings, 4 flagged, 0 validated citations. Five literature queries were sent, including four hardware gaps; queries were `context window system`, `memory usage context window system`, `offloading context window system`, `detailed context window system`, `degradation thresholds context window system`. |
| FlashAttention vs FlashAttention-2 | 24-28 passages, but literature queries were 9-10 generic words (`sequence lengths attention compare flashattention efficient long sequences`). |
| DPO vs KTO | 24 passages; queries were `comparing dpo compare training human preferences`, `application cases compare training human preferences`, etc. |

## Changes

1. **Graph-guided mechanism retrieval** (`kg.mechanism_evidence`): seeds from the question's
   lexical hits, follows typed method/task/metric co-occurrence in the graph, and selects the
   mechanism-stating sentence at exact canonical offsets. It is independent of the embedding
   index, ranks mechanism passages alongside existing evidence groups in `retrieve()`, and
   carries the main question's mechanism passages into `reason_evidence()` before decomposition
   subquestions can spend the budget. No paper id or question term is hardcoded.
2. **Specific literature queries** (`kg._literature_query`): gap terms first, then the question's
   mechanism terms; hardware model names and numeric capacities are stripped, boilerplate-only
   gaps produce no query, and `discover_for_gaps`/`solve` skip `requires_external_info` gaps
   because those need runtime measurements rather than arXiv papers.
3. **Citation-passage support check** (`kg.passage_supports`, wired into `claim_checks` and
   `verify_reasoning`): a cited offset whose passage shares no content term with the claim is
   reported as `CITATION_PASSAGE_MISMATCH`; a DIRECT finding becomes an ASSUMPTION and the
   finding and answer sentence are marked. Regression coverage uses the reported X002 offset
   `[X002:325638-325801]`.
4. **Actionable synthesis** (`compose_reason`): keeps verified narrative, labelled findings,
   computed calculations, recommendations (string or object items), stated assumptions, missing
   evidence (including the model's `missing_evidence` synonym), and an explicit unverified
   hardware-compatibility note when the question names GPU/VRAM/RAM quantities. Synthesis prompt
   now asks for recommendations separately from measured results.

## After on graph copies (same model and configuration)

| Question | After observation |
|---|---|
| 4B / RTX 3050 | KIVI and PagedAttention appear in retrieved evidence via mechanism/semantic retrieval. 4 findings, 0 flagged, 4 validated citations. Answer states the methods' mechanisms, gives 4-bit/16-bit weight calculations (1.86 GiB / 7.45 GiB), separates recommendations, marks hardware compatibility unverified, and lists measured gaps. Only the non-external gaps were sent to arXiv; the hardware gap got no literature query. |
| FlashAttention / FlashAttention-2 | 30 passages; mechanism retrieval adds method sentences. Answer distinguishes what is stated (up to 512 tokens; >1K approximate methods) from missing long-sequence benchmarks. One non-external gap queried; no candidates. |
| DPO / KTO | 21 passages; 6 findings (including a multi-paper DERIVED comparison), 0 flagged, 8 validated citations. Answer states DPO's mechanism and KTO's benchmark results, separates recommendations, and names missing methodology/efficiency comparisons. Queries were shorter and gap-specific (`experimental dpo kto training`, `direct comparisons convergence dpo`), though candidate relevance remains imperfect. |
| Benzene boiling point | `reason()` returns INSUFFICIENT with no valid citation; the model states the corpus lacks the answer. No irrelevant mechanism evidence is returned. |

## Honest limitations

- The 4B synthesis narrative still occasionally cites a number from the question (`RTX 3050`) in
  prose without a supporting passage; the existing number check marks it `[UNSUPPORTED NUMBER]`.
- Some mechanism passages remain imperfect because the canonical PDF text has column/heading
  interleaving; offsets are always exact and verifiable.
- arXiv search quality for generic gap wording was improved by specificity, not solved: a few
  DPO/FlashAttention candidates remain loosely related.
- Full test suite: 87 targeted product tests passed (including the four new regressions). The
  full repository suite had 1283 passed, 8 skipped, and 11 unrelated pre-existing failures
  (missing `transformers`/`psycopg` in this environment and the committed ontology example
  check).
- Production graph SHA-256 remained `7d9d593c3ff5fea0699a720c6172779262180a7605886fdbd24623ad1fbf36fe`
  before and after.
