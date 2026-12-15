# KG-06 — structured scientific claims, grounded extraction and answer validation

Status: implemented and executed end to end on a **copy** of the production graph.
Production `knowledge_graph.sqlite3` was never written —
sha256 `3bd72e1fcd1a47d2d70f435f6e80dcdb5db88cbf10599aab4d2da8caa807a812` before and after.
All runs below used `/tmp/kg06/work.sqlite3` (copy of the production file) with the real local
GLiNER2 endpoint and the real local `qwen3:4b-instruct`.

## 1. The two reported defects, reproduced first

**1a. `validation perplexity -[USES]-> FlashAttention`.** Present in the production graph:

```
USES  'validation perplexity' [metric] -> 'FlashAttention' [method]
USES  'validation perplexity' [metric] -> 'HuggingFace' [method]
 "4, we plot of the validation perplexity throughout training of GPT-2 small/medium,
  using either HuggingFace implementation or our FlashAttention implementation."
```

The cue phrase `using` sits between the metric and both implementations, so the extractor read
it as "the metric uses them". The sentence reports *how a metric was plotted*, not that a
quantity employs a method. Nothing in the graph recorded that an edge might be wrong, so
`graph_evidence` offered it as evidence like any other relation.

**1b. FlashAttention-2 credited with FlashAttention's numbers.** The FA2 paper restates the
prior result (offsets 5337–5801): *"This yields 2-4× wall-clock time speedup over optimized
baselines, up to 10-20× memory saving … while FlashAttention is already 2-4× faster than a
standard attention implementation"*. The graph stored only the mentions
(`speedup [metric]`, `memory [metric]`, `FlashAttention-2 [method]`) with no link between a
number and its owner, so retrieval offered that sentence as a FlashAttention-2 passage and the
generator attributed it to FlashAttention-2. Citation offsets validated because the offsets
were real — the failure was in the representation, not the citation check.

## 2. What was added (smallest practical representation)

Same database, same code path, no second architecture, no migration of existing data:

| table / column | purpose |
|---|---|
| `claims` | subject, predicate, object, result, baseline, value, unit, conditions, limitation, role, `evidence_start/end/text`, `extraction_model`, `status`, `paper_id`, `chunk_index`, optional `subject_entity_id`/`object_entity_id` |
| `claim_spans` | the evidence spans of a claim; one row per claim here because no statement recurred at a second span in these two papers — the key allows several |
| `claim_runs` | per-paper `RUNNING`/`PARTIAL`/`COMPLETE`/`FAILED`, finished chunk indices, counts, rejection tally, timestamps |
| `relations.validation`, `relations.validation_detail` | semantic verdict on every cued edge, historical rows included via `ALTER TABLE` |

`claim_id = sha256(paper, subject, predicate, object, value, baseline, role)` — content
addressed, so the same statement is one claim, a different number or baseline is a different
claim, and contradictions stand side by side. Nothing was overwritten or deleted.
`status = UNVERIFIED_EXTRACTED` on every claim. Entity linkage is an exact normalised surface
match only (111 linked, 24 left unlinked rather than guessed).

## 3. Relation quality

`judge_relation()` gives every cued edge a verdict from what the type can actually decide: a
measure is never an agent, so `USES` with a metric subject is `FLAGGED`. Because extractor types
are themselves wrong on some surfaces (`PPO [metric]` in the DPO paper), the type is not used as
a truth test — the cue, offsets and evidence are unchanged and the row is kept, only excluded
from retrieval evidence. `connect()` re-judges every row against the current rule, so a verdict
is never stale.

Executed on the production copy (72 relations): **56 `SUPPORTED`, 16 `FLAGGED`**, all
`SUBJECT_TYPE_METRIC_CANNOT_USE`, and the two reported `validation perplexity -[USES]->
FlashAttention/HuggingFace` rows are among them. `python3 kg.py validate-relations` prints the
tally.

## 4. Extraction — executed, measured

| paper | chunks | wall clock | claims stored | rejected | skip/other |
|---|---|---|---|---|---|
| ARXIV:2307.08691 FlashAttention-2 | 29/29 | 13:42:25 → 14:00:12 (17.8 min) | 39 | 55 | — |
| ARXIV:2205.14135 FlashAttention | 84/84 | 15:14:50 → 15:18:28 on the final resumed run (earlier attempts lost to two endpoint timeouts) | 96 | 184 total incl. skips | 14 table chunks `SKIPPED_TABLE`, 2 `MALFORMED_JSON`, 168 validation rejections |

Throughput is ~37 s per chunk on this host and `qwen3:4b-instruct`; the corpus-wide runtime is
therefore ≈ 113 chunks × 37 s ≈ 70 min for these two papers, dominated entirely by the model
call. Both papers are now extracted with the **same** code revision.

Rejected objects are counted with their reason, never silently dropped. Observed reasons:
`SUBJECT_NOT_IN_EVIDENCE` (the model named the wrong subject — the misattribution this exists
to stop), `VALUE_NOT_IN_EVIDENCE`, `BASELINE_NOT_IN_EVIDENCE`, `VALUE_NOT_NUMERIC`,
`UNIT_NOT_A_UNIT`, `EVIDENCE_NOT_VERBATIM`, `UNKNOWN_ROLE`, `MALFORMED_JSON`,
`SKIPPED_TABLE`.

### Observed local-model behaviour (demonstrated, not assumed)

- It reliably extracts numbers with baselines and roles (`2-4×` vs *optimized baselines*,
  `225 TFLOPs/s` on an A100, `1.3-2.5×` vs FlashAttention in Triton).
- It correctly labels prior work: every `2-4×`/`10-20×` figure in the FA2 paper is stored with
  **FlashAttention** as subject and `PRIOR_WORK` where the sentence is a restatement.
- It sometimes writes the number into the predicate and leaves `value` empty; the value is
  then read off the validated sentence (`stated_number`), never invented.
- It occasionally quotes across a sentence boundary; the claim keeps the one sentence that
  carries its subject/value, so a second statement's number cannot leak in.
- It mis-times out on experimental-setup paragraphs followed by benchmark tables; the
  completion is capped and table chunks are skipped with a recorded reason.

## 5. Acceptance — executed answers

All questions were answered by the real system on the copy. Full answers are in
`/tmp/kg06/a.html` and the transcripts below; no answer is written into code.

### Q1 — three main algorithmic improvements of FlashAttention-2 vs FlashAttention

```
ANSWER
(1) tweaking the algorithm to reduce the number of non-matmul FLOPs [ARXIV:2307.08691:17263-17647];
(2) parallelizing the attention computation, even for a single head, across different thread
    blocks to increase occupancy [ARXIV:2307.08691:2491-2954];
(3) distributing the work between warps within each thread block to reduce communication
    through shared memory [ARXIV:2307.08691:2491-2954]. [UNSUPPORTED: subject absent from evidence]
```
Correct list from the paper's own sentence; the marker is genuine — the cited 2491–2954 span is
the enumeration sentence and does not itself say "FlashAttention".

### Q2 — computational vs IO vs memory complexity

```
ANSWER
…computational complexity refers to the number of floating-point operations (FLOPs), while IO
complexity refers to the number of memory accesses (e.g., HBM accesses). FlashAttention reduces
HBM accesses significantly… Θ(N²d²M⁻¹) … lower than Θ(Nd + N²) of standard attention
[ARXIV:2205.14135:29543-29691]. Memory complexity is not explicitly defined in the retrieved
passages.
MISSING EVIDENCE: no formal definition of "memory complexity"…
```
The earlier run reported nothing found; after retrieval ranking was corrected the FLOPs sentence
(`ARXIV:2205.14135:25846-26147`) and the HBM-access theorem now lead the evidence.

### Q3 — reported speedups and their baselines

> FlashAttention achieves a 2–4× wall-clock time speedup over a standard attention
> implementation and over optimized baselines. On GPT-2 (seq. 1K) 3× vs the HuggingFace
> implementation and up to 1.7× vs Megatron-LM. FlashAttention-2 achieves around 2× over
> FlashAttention under different settings, and up to 2.8× vs a baseline without FlashAttention
> and up to 1.3× vs FlashAttention end-to-end on GPT-style 1.3B/2.7B models.
> 6 citations, all validated, 0 flagged.

Both sides are attributed to the method that reported them, with the baseline named.

### Q4 — limitations

> Standard attention's materialisation of S and P in HBM; more values kept in SRAM in the
> backward pass than the forward pass; the forward pass reaching only 30–50% of theoretical
> FLOPs/s; the 1.5x–2x H100 headroom left to future work.
> 7 citations validated. Limitation claims are retrieved by **role**, not by word overlap.

### Q5/Q6 — publications not integrated

`Can weight quantization, KV-cache quantization and efficient attention be combined?` and
`Propose an evidence-grounded inference strategy for a 4B model on a GPU with 6 GB VRAM.` both
return **MISSING EVIDENCE** naming exactly what is absent. PagedAttention, GPTQ, AWQ and KIVI
are not in the graph, so no evidence is invented.

### Invariants checked

| check | result |
|---|---|
| claims persisted | 135 rows, 135 spans, 2 papers |
| every claim has traceable source evidence | offsets quoted verbatim from canonical text; `claim_spans` row per claim |
| prior-work results attributed correctly | every 2-4×/10-20× claim in the FA2 paper has subject `FlashAttention` |
| invalid metric→method USES not presented as knowledge | 16 `FLAGGED`, excluded from `graph_evidence` |
| reprocessing creates no duplicates | re-run returns `ALREADY_COMPLETE`; claim count unchanged |
| existing retrieval still operational | `tests/test_kg_v3_retrieval.py` green |
| unrelated question → insufficient evidence | `What is the boiling point of benzene?` → `NO_EVIDENCE`, no model call |
| production data unchanged | sha256 identical |

## 6. Known limits

- Deterministic claim checks can **disprove** an attribution (a subject or number absent from
  the cited span) but cannot prove entailment; the UI says so explicitly.
- Table-only chunks are skipped rather than mined; the numbers in them are reachable through
  the sentences that report them, not through the grid.
- Role classification is the model's; `RESULT` dominates (88 of 135) because most sentences in
  these two papers report outcomes.
- One endpoint timeout during extraction is handled (run marked `FAILED`, chunks kept, resume
  from the failed chunk), but each timeout costs the remaining run time.

## 7. Verification run

```
python3 -m pytest tests/test_kg_v1.py tests/test_kg_v2_ingest_pdf.py \
  tests/test_kg_v3_retrieval.py tests/test_kg_v4_ui.py tests/test_kg_v6_claims.py -q
43 passed in 50.94s
```
