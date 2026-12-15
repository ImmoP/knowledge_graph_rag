# KG-09 — bounded scientific problem solving: executed results

**Status: functionally implemented and tested; not scientifically validated.** The ten KG-09
tests and the full product suite pass, and the Q1–Q8 acceptance was executed end to end
against a copy of the production graph with the real local model. That establishes that the
pipeline runs, is bounded, and refuses or flags what it cannot support. It does **not**
establish that the surviving findings are scientifically correct: verification is
deterministic string, offset and number checking, not entailment, and no independent model,
human reviewer or benchmark judged the answers. Section 3 and section 7 state the concrete
limits observed.

All reasoning runs are on a copy of the production graph (`/tmp/kg09/accept.sqlite3`, copied
from the repository file). The production graph was never written: `sha256 =
e10ba9b67f1dc42960a755dccab55f4d800afa083278d41778ee0283047be676` before and after, counts
unchanged (7 papers, 811 claims, 813 claim spans, 2304 entities, 6324 mentions, 72 relations,
21580 search rows, 2449 embeddings), `integrity_check` ok. No paper was re-extracted, no claim
was re-extracted, no model was trained or downloaded.

## 1. What was built

A second answer path over the existing retrieval and the existing local model. Two model calls
maximum, one retrieval refinement, one generation lock, one deadline. `ask` is unchanged.

| stage | function | model call | bound |
|---|---|---|---|
| route | `complex_question()` | 0 | words ≥ 14, ≥ 2 graph seeds, or a complex cue word |
| plan | `plan_question()` / `plan_validate()` | 1 (`num_predict` 400) | 4 subquestions, 5 items per list; malformed → deterministic fallback |
| evidence | `reason_evidence()` | 0 | reserved share per subquestion, shared dedup pool, 1 refinement, 5600 + 900 appendix chars |
| quality | `quality_check()` / `sanitize_claim()` | 0 | offset equality, bibliography refusal, claim field verification |
| synthesis | one `llm_chat` under `ollama_lock` | 1 (`num_predict` 1400) | JSON schema, truncated replies salvaged object by object |
| verification | `verify_reasoning()` | 0 | citations, premise count, numbers, subjects, absent names |
| computation | `safe_eval()` / `auto_calculations()` | 0 | AST whitelist, ≤40 nodes, exponent 0–12, result < 1e30 |

`kg.py reason`, `ui.py` mode selector + `reason_html()`, `tests/test_kg_v9_reasoning.py`
(10 tests). No schema change, no migration, no new table, no new dependency.

### Evidence-quality findings in the production data (measured, not assumed)

- **Persisted claim fields disagree with their own quote.** Of 811 stored claims, 427 either
  have no value or a value that is not verbatim in the quoted sentence (`0.5` was read out of a
  table row, `312 TFLOPs/s` out of a sentence that states `225`). Reasoning therefore keeps a
  claim's `subject`/`value`/`unit`/`baseline`/`conditions` only where the quoted sentence itself
  states it; the rest is dropped and reported. The stored rows are untouched.
- **Overlapping claim spans.** The same statement is stored at several offsets (e.g.
  `ARXIV:2205.14135` 49504-49656 four times, 2858-3373 twice). The shared evidence pool is
  deduplicated by canonical span, so a repeated statement is paid for once.
- **Bibliography boundary.** `body_span()` ends every paper at the first `References` /
  `Bibliography` heading, which also drops everything after it. Measured on the corpus:

  | paper | body ends (char) | text after it | appendix heading found after references |
  |---|---|---|---|
  | ARXIV:2205.14135 | 53241 | 97844 chars, 518 sentences, 29 claims | 73599 `A Related Work` |
  | ARXIV:2305.18290 | 52033 | 66837 chars, 266 sentences, 21 claims | 71117 `A Mathematical Derivations` |
  | R030 | 64621 | 70257 chars, 313 sentences, 20 claims | 114222 `A Additional Evaluations` |
  | X001 | 87679 | 157447 chars, 426 sentences, 4 claims | 107345 `Appendices` |
  | X002 | 446960 | 348024 chars, 1896 sentences, 201 claims | 587885 `A Author contributions` |
  | ARXIV:2307.08691 | 74577 | 4212 chars, 33 sentences, 0 claims | none |
  | PDF:b3bcdada… | 63517 | 40056 chars, 199 sentences, 29 claims | none |

  So yes: valid appendices were excluded. `appendix_start()` detects the post-reference heading
  and requires prose around it (a bibliography entry is rejected by author-list, year, arXiv,
  DOI and `, ` shapes). Reasoning admits those spans and labels them `region="appendix"`; the
  production boundary and every production read path are unchanged. Reasoning evidence in the
  acceptance run contained both `body` and `appendix` spans for Q1–Q7.

## 2. Acceptance: existing path vs reasoning path, real local model

Same copy, same `qwen3:4b-instruct`, `temperature 0.1`, sequential. `calls` is model calls,
`ev` retrieved passages in the synthesis prompt.

| Q | fast status | fast s | reason status | calls | reason s | ev | findings | multi-paper | valid/invalid cites | flagged |
|---|---|---|---|---|---|---|---|---|---|---|
| Q1 | OK | 50.9 | OK | 2 | 71.8 | 27 | 4 | 0 | 4/0 | 3 |
| Q2 | OK | 81.0 | OK | 2 | 80.2 | 25 | 6 | 0 | 6/0 | 0 |
| Q3 | OK | 39.2 | OK | 2 | 68.6 | 28 | 1 | 0 | 1/0 | 0 |
| Q4 | OK | 16.8 | PARTIAL | 2 | 64.2 | 28 | 1 | 0 | 0/1 | 1 |
| Q5 | OK | 85.4 | OK | 2 | 142.4 | 17 | 4 | 1 | 6/0 | 0 |
| Q6 | OK | 20.1 | OK | 2 | 63.5 | 21 | 4 | 0 | 4/0 | 0 |
| Q7 | OK | 21.0 | OK | 2 | 69.2 | 29 | 4 | 0 | 4/0 | 0 |
| Q8 | OK | 3.0 | INSUFFICIENT | 1 | 1.4 | 8 | – | – | – | – |

Mean latency 39.7 s (fast) vs 70.2 s (reasoning) on this host; whole 8-question run 878.8 s.
Every plan came from the model (`source=model`) with 4 subquestions.

### Per-question outcome

**Q1 — FlashAttention / FlashAttention-2, exact attention.** Reasoning named tiling (blocks of
Q/K/V from HBM to SRAM, no materialised N×N matrix), FlashAttention-2 work partitioning and
2–4× speedup, each cited. Three of its four findings are flagged: the model attributes
"partition work between warps" and "maintains exact attention" to sentences that do not name
FlashAttention-2 / FlashAttention. That is the attribution check doing its job on a real 4B
failure — the statement is plausible, the cited span does not say it.

**Q2 — DPO vs KTO.** Six direct findings (objectives, data source, `πref = π_SFT`
initialisation, KTO ≥ DPO on winrate), all citations valid, no flags. Decomposition used four
subquestions (objective, data, shared assumptions, differences). A cross-paper conclusion is
reported as DIRECT per paper rather than DERIVED: the model did not combine, it listed.

**Q3 — 6 GB VRAM long-context strategy.** One direct finding (FlashAttention/block-sparse
enable 16K context, Path-X), then a partial strategy built on it plus "16k context at the cost
of an 8K model", with the missing 6 GB measurements named. PagedAttention, GPTQ, AWQ and KIVI
are **not** claimed as present; the deterministic coverage note states the opposite:

> Corpus coverage (deterministic): of the methods the graph knows, only flashattention,
> flashattention-2, gpt-style models, hutter prize, language model, ppo-based rlhf occur in the
> retrieved passages. Any other method, system, engine or quantisation scheme a complete design
> would need is not in the corpus, and nothing here supports it.

**Q4 — what cannot be concluded for an RTX 3050.** Reasoning answers the question with a
negative conclusion (no paper evaluates the RTX 3050, the only nearby datum is 0.147 s on an
A100-class setup) and names the missing benchmark categories. Status `PARTIAL` because its one
finding cited a span that does not exist (`ARXIV:2205.14135:80189-80249`); it was marked
`[UNVERIFIED CITATION]`, re-labelled ASSUMPTION and flagged. The fast path answered this
question with prose and **zero** validated citations; reasoning refused to present that as
evidence.

**Q5 — combining FlashAttention with preference optimisation.** One DERIVED finding, two papers
as premises, three valid citations:

> FlashAttention addresses computational efficiency during the attention mechanism phase of
> training, while preference optimization addresses model alignment through human preference
> signals during the fine-tuning phase; these components operate at different stages of the
> training pipeline and target distinct problems — attention efficiency versus alignment via
> preference signals. [ARXIV:2307.08691:6382-6576] [ARXIV:2305.18290:8678-8815]
> [ARXIV:2305.18290:6421-6548]

This is the required successful cross-paper conclusion. It is labelled inference, not a
verified experimental result, and the answer says the combination is not in the corpus.

**Q6 — four-billion-parameter weight storage.** Three deterministic calculations, labelled
COMPUTED with inputs and assumption:

| precision | expression | bytes | GiB |
|---|---|---|---|
| 4-bit | `parameters * bits / 8` = 4e9 × 4 / 8 | 2,000,000,000 | 1.863 |
| 8-bit | 4e9 × 8 / 8 | 4,000,000,000 | 3.725 |
| 16-bit | 4e9 × 16 / 8 | 8,000,000,000 | 7.451 |

The GiB values are checkable by hand (2e9/2³⁰ = 1.8626). The answer keeps them apart from
published numbers and states the assumption (weights only; no activations, KV cache, optimizer
state, alignment). A first pass of this question produced a fabricated DIRECT finding
("one parameter requires 0.5 bytes" citing a DPO passage about reward initialisation): the
number check flagged it and the citation relevance check flagged the span.

**Q7 — additional evidence for a complete memory-efficient inference system.** Four direct
findings and a missing-evidence list (dynamic workloads, cross-platform, long-term stability,
quantisation effects), plus the same corpus-coverage note. No absent technique is claimed.

**Q8 — boiling point of benzene.** Routed to the fast path (not complex), no citation survives
validation, so the reasoning result is `INSUFFICIENT` with no answer text and one model call.
The CLI exits 1; the interface shows the standard "insufficient evidence" banner and the
retrieved passages. Verified on the CLI and through the UI.

## 3. The 4B model's demonstrated limits

Concrete, from the runs above — not a recommendation:

1. **Misattribution across sentences** (Q1: 3/4 findings). A cited span in the same paragraph
   is treated as support for the whole claim. Deterministic naming catches it; the model does
   not.
2. **Fabricated offsets** (Q4). One citation named a range that was never retrieved. Caught,
   replaced, counted — but it means the model will invent an offset when the answer is a
   negative.
3. **Truncation.** A 900-token synthesis bound cut a JSON reply mid-object (Q4/Q5). Replies are
   now decoded object by object and finished findings kept, and the limitation is reported. At
   1400 tokens this occurred once more (Q5, salvaged: 1 of 4 findings).
4. **Lists instead of synthesis.** Asked to compare DPO and KTO it produced six accurate direct
   findings and no derived one; the DERIVED requirement had to be stated explicitly in the
   prompt, and Q5 then produced one.
5. **No cross-paper arithmetic.** Every calculation in the acceptance run came from the
   deterministic path; the model requested none it could not get right.

A larger model would plausibly reduce (1)–(4); none of them breaks the pipeline, and the
guards are what make the output usable. That is the evidence needed before recommending a
different model, and it is recorded here rather than acted on.

## 4. Resource limits as executed

- Model calls per complex question: exactly 2 (plan, synthesis); 1 when nothing is retrieved.
- Subquestions: 4 of 4 allowed, never more; a reply with 9 was trimmed to 4 and reported.
- Retrieval refinement: ≤ 1 round per question; used in Q3 and Q6 (the run reports it as a
  limitation, `One targeted retrieval refinement was used.`).
- Evidence in prompt: 17–29 passages, each ≤ 5600 + 900 characters by construction.
- Wall clock: 47–142 s per complex question, 1.4 s for the insufficient one; 300 s deadline
  checked before synthesis.
- The same `ollama.lock` serialises extraction, `ask` and `reason`; no overlap was observed.

## 5. Tests

```
83 passed in 83.96s
```

New file `tests/test_kg_v9_reasoning.py` (10 tests): bounded/validated plan and fallback on an
unreachable model, fast-path routing, per-subquestion evidence reserved within budget with no
duplicate spans, appendix detection with the production boundary unchanged, claim-field
verification against the quote, bibliography/offset refusal, `safe_eval` refusal of calls,
attributes, division by zero and large powers, weight-storage computation from the question,
DERIVED needing two papers, unsourced numbers and absent names flagged, the two-call end-to-end
run with a cross-paper finding and the UI page, and insufficient evidence with no synthesis
call. The model is a stand-in speaking the same JSON contract; no network in tests.

## 6. Operator commands

```bash
# reasoning about complex questions (reads only; no schema change)
python3 kg.py reason "Can FlashAttention and preference optimization be combined in a training pipeline?"
python3 kg.py reason "..." --budget 5600 --subquestions 4 --depth 2 \
    --url http://<llm-host>:11434/api/chat --model qwen3:4b-instruct
python3 kg.py reason "..." --no-semantic          # lexical + graph only

# the interface: question form, Mode = Scientific reasoning
python3 ui.py

# regression
python3 -m pytest tests/test_kg_v9_reasoning.py -q
```

Exit codes for `reason`: `0` OK/PARTIAL, `1` insufficient evidence, `2` the local model is
unreachable (retrieval still works; use `retrieve`).

## 7. Remaining limitations

- Verification reads characters. It disproves attributions and numbers; it cannot prove
  entailment, and a passing finding is not a validated scientific result. The interface says so.
- The model call is not independent verification; a second call to the same 4B model would not
  be.
- Appendix admission is heuristic: a heading line after the references plus surrounding prose.
  It found the appendices of 5 of 7 papers and correctly found none in the other two.
- A citation can be off-topic without any numeric or naming error (Q4's fabricated span was
  caught; a plausible-but-wrong span inside one sentence is not always).
- The coverage note lists only methods the graph typed as `method` and found inside a retrieved
  span; an untyped technique the corpus does mention is not listed (it is still not claimed).
