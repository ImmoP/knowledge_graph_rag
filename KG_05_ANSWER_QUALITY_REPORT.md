# KG-05 — Real-world answer quality

Executed against a **copy** of the production graph (`/tmp/kg05/work.sqlite3`). The repository
`knowledge_graph.sqlite3` was never written: it is byte-identical to the copy at the end of the
run (sha256 `deec6b5f509b1355`). No model was trained, no entity relabelled, no annotation
performed. All 31 KG tests pass.

## The reported failure, reproduced

`"What are the mathematical differences between KTO and DPO?"` on the unmodified code:

| | before |
|---|---|
| passages | 19 |
| KTO paper (`PDF:b3bcdada…`) | 18 |
| DPO paper (`ARXIV:2305.18290`) | 1 |
| validated citations | 0 |
| answer | `MISSING EVIDENCE` |

Three of the four real questions returned `MISSING EVIDENCE`; only the DPO/RLHF question
answered.

## Diagnosis: four separate causes, not one

**1. Retrieval — one entity monopolised the budget (dominant).**
`merge_evidence` interleaved two flat rankings and then filled the character budget in order.
The KTO paper matches `kto` 182 times against the DPO paper's 123 `dpo` matches and has far more
`mathematical`-adjacent prose, so it filled the window before the other paper was read at all.
Graph evidence was also question-blind: `mention_passage` returned ±120 characters around a bare
mention, so 8 of 19 passages were the word "KTO" or "DPO" with no claim attached.

**2. Retrieval — the question's aspect words were never used.**
`query_terms` dropped `mathematical` (it indexes as a rare token: 1 sentence per paper) and kept
`differences`, so the query degenerated to "kto OR dpo". Nothing asked the index for *loss*,
*objective*, *gradient* or *equation*, which is what the question is about.

**3. PDF extraction — genuine but secondary.**
`pdftotext -layout` merges the two columns of a two-column page onto one line. In the KTO paper
39% of lines carry a column gutter; 11% of its sentences are two unrelated sentences spliced
together. The decisive KTO loss, eq. 7, sits inside such a span:

```
This challenges conven-
     tional wisdom, … reward             Where λy denotes λD (λU ) when y is desirable(undesirable)
     … the right inductive bias.                    LKTO (πθ , πref ) = Ex,y∼D [λy − v(x, y)]     (7)
```

The information was **present in the canonical text and inside the FTS index** — `"lkto"` matches
that exact span. Re-extraction was therefore not required.

**4. Generation — not the cause.**
The model answered correctly whenever the equations were in the window and said so plainly when
they were not.

## What was changed (`kg.py`)

- `INTENT_ASPECTS` / `intent_aspects` — the question's aspect (mathematical, datasets, rationale)
  expands into the terms the index is actually asked for. Matched by regex on the question, not
  by entity name: **KTO and DPO are not hardcoded.**
- `seed_entities` — one seed per surface, typed by its best-supported reading. `dpo` arrived as
  method/metric/task; the method reading (89 mentions vs 15) is used. No stored entity is
  relabelled.
- `entity_evidence` — one FTS query **per seed entity**, scoped to it and AND-ed with the
  question's aspects, so no entity can starve another. Reranked towards sentences that state an
  objective or carry the asked-for mention type; results rows (`TABLE_ROW`) excluded.
- `entity_variants` — the paper's own notation (`LKTO`, `LDPO`) is reachable from the question's
  plain word, using stored surfaces only.
- `allocate` — the context budget is spent per group (one per entity, plus the two global
  rankings), not first-come-first-served.
- `passage` / `sentence_at` — a mention is quoted as its whole sentence, not a ±120 char window,
  with stranded clause fragments (`Eq.`, `(i.e.`) widened back into their sentence.
- `split_columns` / `document_gutter` — a **reading view**: the same characters re-ordered at the
  document's column gutter. Render-time only; canonical text, offsets and the FTS index are
  untouched, and `Evidence.view` records that the quoted rendering used it.
- `SYSTEM_PROMPT` — partial answers allowed, comparisons addressed per entity, exact citation
  syntax (`[PAPER:START-END]`, never `[PAPER:<id>:START-END]`).

## After

| question | passages | papers | validated citations | answer |
|---|---|---|---|---|
| mathematical KTO/DPO | 17 | 2 | 4 | both losses + KTO gradient stated, partial gaps named |
| datasets KTO/DPO | 20 | 2 | 2 | `[SHP, HH, OASST]` + Anthropic HH, scoping caveat stated |
| DPO vs RLHF | 19 | 2 | 6 | closed form, no RL loop, efficiency, quality parity |
| why KTO needs no pairs | 21 | 2 | 3 | direct-quotation answer, mechanism gap named |
| benzene boiling point | 0 | — | 0 | `NO_EVIDENCE`, no model call |

Retrieved target recall, measured against spans read out of the papers: 16/18 across the four
questions (was 0 for the mathematical one).

**Q1 after, verbatim:** the DPO objective `[ARXIV:2305.18290:20260-20579]` and the KTO gradient
`[PDF:b3bcdada6c8c4fa5:83081-83465]`, both quoted correctly, plus the abstract's
"directly maximizes the utility of generations instead of maximizing the log-likelihood of
preferences" `[PDF:b3bcdada6c8c4fa5:7647-8135]`.

## What the citations actually support

Every citation offset was checked against the canonical text and against the retrieved set: no
citation names a span that was not retrieved, and every cited span returns non-empty canonical
text. That is a **binding** check, not entailment. Spot-checked against the papers, the equations
are transcribed correctly; the *comparison* sentences around them are still the model's own
reasoning and are labelled `INFERENCES` — which is the intended contract.

Two residual defects, both visible in the transcript rather than in the offsets:

- Q4's answer leans on a span that is itself a merged-column extract, so the quotation reads
  slightly worse than the reading view does. The mechanism gap it names is real.
- Model prose is not deterministic; Q2 and Q4 alternate between answering and declining across
  identical retrievals when the retrieved text is itself garbled.

## Boundaries held

No training, no NER work, no annotation, no holdout, no governance stage, no cloud call, no
vector database, no canonical-text rewrite, no relabelling. The reading view is a render-time
projection with explicit provenance.
