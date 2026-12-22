# KG-13 — controlled local 4B vs cloud DeepSeek V4.1 Solve comparison

Scope: one question, one frozen retrieval/prompt, two synthesis models, plus two small product
defect fixes. No new papers, no retraining, no schema or architectural framework, and the
production graph was read-only (hash verified unchanged before and after).

## 1. Reproduction and frozen prompt

Reproduced the latest successful RTX 3050 Solve run on a copy of the production graph using the
existing local model and pipeline:

- Question: *Develop an evidence-grounded strategy for running a 4B language model with the
  longest practical context window on an NVIDIA RTX 3050 with 6 GB VRAM and 16 GB system RAM.*
- Local model: `qwen3:4b-instruct-2507-q4_K_M` served by the local Ollama host (address omitted).
- Result: stop `same_gaps_repeated`, 2 model calls, 87.45 s, 27 evidence passages from 8 sources
  (including KIVI, PagedAttention, FlashAttention, GPTQ/nuQmm). Verification: 5 findings,
  0 flagged, 7 valid citations, 1 multi-paper finding.
- Frozen artifacts in a temporary local workspace (`frozen/`): the exact synthesis system prompt
  (2,989 chars), user prompt (9,755 chars, 27 passages), both model responses, and SHA-256
  hashes. Retrieval ran once; both models received the same system/user prompt and question.

Operator approval was obtained via an explicit confirmation form before any retrieved corpus
passage was sent to Ollama Cloud.

## 2. Controlled comparison

| Dimension | A — local Qwen 4B | B — DeepSeek V4.1 Flash (cloud) |
|---|---|---|
| Model | `qwen3:4b-instruct-2507-q4_K_M` (Ollama) | `ollama-cloud/deepseek-v4.1-flash:1214` |
| Synthesis latency | 34.07 s (recorded synthesis call) | 49.28 s (completion wall) |
| Tokens (synthesis call) | 3,719 prompt (same frozen prompt); 566 output on an identical-prompt repetition | 3,370 input / 13,814 output (provider usage) |
| Findings / flagged | 5 / 0 | 18 / 1 |
| Valid citations / invalid | 7 / 0 | 23 / 0 |
| Multi-paper findings | 1 | 4 |
| Response size | 3,018 chars | 9,495 chars (JSON parsed cleanly) |
| Scientific conclusions | Correctly names PagedAttention, KIVI, FlashAttention as memory levers; claims a combined strategy extends context on a 4B model; does not state exact context limit; marks hardware unverified and lists missing evidence. | Same three levers, with more precise mechanisms (block tables, KIVI full-precision portion, FlashAttention without approximation); explicitly separates 7.45 GiB 16-bit vs 1.86 GiB 4-bit against 6 GB VRAM; refuses to claim measured RTX 3050 compatibility or a context number. |
| Cross-paper combination | One DERIVED finding combining KIVI + PagedAttention + FlashAttention; asserts the combination enables a 4B extension without a measured basis. | Four multi-paper findings; separates supported mechanism combination from inference and explicitly flags combination as not experimentally verified. |
| Practical recommendations | 5 actions; includes unsupported "128 to 512 tokens" estimate and "default of 5 or fewer" in-context examples not supported by the evidence; recommends KV 2-bit/ternary as if directly for 4B. | 6 actions; recommends measuring the sequence-length sweep, treating RTX 3090 speedup numbers as non-transferable, and validating 4-bit weights + KV quantization on target hardware. |
| Citation-to-claim support | All 7 citations valid; one claim about FlashAttention's long-document capability cites a runtime/memory measurement passage; recommendation numbers (128–512, 5 examples, 75%) lack cited support. | 23 valid citations across 18 findings; 1 finding flagged by deterministic verification because it mixes calculated 7.45/1.86 GiB with a paged-KV citation and was marked `[UNSUPPORTED: citation passage mismatch]`; recommendations cite no unsupported numbers except the supplied weight calculations. |
| Missing hardware info | Recognises no direct RTX 3050 or 4B measurements; explicitly lists missing evidence and unverified hardware compatibility. | Recognises and names ten specific missing items, including architecture/KV-cache formula, RTX 3050 compatibility, CPU offloading, quantization metadata overhead, and software support; states RTX 3090 data is not transferable. |
| Unsupported assumptions | Assumes offloading/VRAM behavior and specific context range; narrative says system RAM "may not be sufficient" without evidence. | Labels target hardware and software compatibility as assumptions, labels the 4B fit implication as derived from calculations, and proposes a testable hypothesis. |

Verification note: both model outputs were processed with the same product verification and
composition functions. The local output passed all checks; the cloud output had one flagged
finding carrying `TERM_NOT_IN_EVIDENCE: DERIVED`, two calculated-value checks
(`NUMBER_WITHOUT_SOURCE` for 7.45/1.86; the deterministic calculation writes 7.451), and a
`CITATION_PASSAGE_MISMATCH`. Generation options were not identical: local used
`think=false`, `temperature=0.1`, `num_predict=1400`; the cloud call used the provider default
(reasoning enabled) with the same system/user instructions and evidence.

## 3. Defect fixes

1. **User-supplied GPU identifiers no longer flagged as numerical findings** (`kg.py`,
   `IDENTIFIER`): masks `RTX/GTX/RX/Arc` model identifiers with optional vendor and suffix
   (`RTX 3050`, `NVIDIA RTX 3050`, `RTX 3050 Ti`, `GTX 1660 SUPER`, case-insensitive) before
   number checking, in both `claim_checks` and `verify_reasoning`.
2. **Corpus coverage distinguishes retrieval misses from absent knowledge** (`kg.py`,
   `coverage_note`): now reports the methods evidenced by retrieved passages, states the total
   graph method count and how many are in the graph but not retrieved for this question (with
   examples), and reserves "absent knowledge" for methods not in the graph. A retrieval miss is
   no longer reported as "not in the corpus".

Regression tests added in `tests/test_kg_v9_reasoning.py`.

## 4. Assessment and recommendation

- The local 4B model is the dominant limitation for answer quality: it produces fewer findings,
  weaker cross-paper synthesis, unsupported concrete recommendations (128–512 tokens, 5
  examples, 75% memory reduction), and misses the weight-fit calculation in its narrative.
  The retrieval pipeline supplied 27 passages including KIVI and PagedAttention; the model
  often used them shallowly or added unsupported elaboration.
- The pipeline contributes limitations too: the frozen evidence contains imperfect
  two-column/interleaved passages, one PagedAttention passage is garbled, and the
  synthesis prompt's evidence budget forces a small passage set. However, the cloud model
  extracted substantially more valid claims from the same evidence, so the model gap is larger
  than the retrieval gap for this question.
- **Recommendation:** support an **optional cloud reasoning backend** behind explicit operator
  consent and clear data-boundary disclosure. Keep local 4B as the default/offline path; add
  no new framework—reuse the existing `llm_chat` seam with an endpoint/model/optional API key,
  keep prompt/evidence freezing and deterministic verification, and never send corpus passages
  without approval. Cloud use should remain opt-in because it transmits corpus text to a
  third party and changes latency/cost/tokens (the cloud response used ~17k tokens vs ~4.3k
  local measured tokens on an identical-prompt repetition and was ~15 s slower for this
  prompt).

## 5. Verification

- `python3 -m py_compile kg.py tests/test_kg_v9_reasoning.py` → OK.
- `KG_DATA_DIR=<kg-data> python3 -m pytest tests/test_kg_*.py -q` → **137 passed**.
- Targeted comparison outputs and frozen prompts were kept outside the repository.
- Production graph SHA-256 unchanged (verified before and after; value omitted from publication).
