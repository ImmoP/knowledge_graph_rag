# KG-08 — incremental semantic retrieval: executed results

All runs are on copies of the production graph. The repository graph
`knowledge_graph.sqlite3` was never written: `sha256 = d9fe370d6f2a99b9…` before and after.
No paper was re-extracted, no claim was re-extracted, no model was trained or downloaded by
`kg.py`.

## 1. Infrastructure found, and the model choice

| what | state found |
|---|---|
| Ollama on `<llm-host>:11434` | up, 0.40.22; holds `qwen3:4b-instruct`, `qwen2.5-coder:7b` (`/api/ps`: no embedding model) |
| `POST /api/embed` there | `{"error": "This server does not support embeddings. Start it with --embeddings"}` |
| GLiNER2 on `:8001` | unchanged, untouched |
| Hugging Face cache on this host | `BAAI/bge-small-en-v1.5` (133 MB, complete snapshot `5c38ec7c`), `distilbert/distilroberta-base` |
| Python | system 3.14/3.11 have no `torch`; `.venvs/a6s5a` (3.11.15, torch 2.2.2, transformers 4.44.2) does |

Chosen: **`BAAI/bge-small-en-v1.5`** — 33M parameters, 384 dimensions, CLS pooling, CPU. It is
already cached locally, needs no Ollama restart (which would disturb the running LLM), and
cannot compete with GLiNER2 or `qwen3` for GPU: it runs in a child process restricted to
2 torch threads by `KG_EMBED_THREADS`. Installing anything else was unnecessary, so the exact
install command is documented in `README.md` rather than executed.

## 2. What was built

- `embed.py` — child-process embedder, one JSON request per stdin line, one reply per line.
  `HF_HUB_OFFLINE=1`; the model is resolved from the cache (`KG_EMBED_MODEL_DIR` overrides).
  An uncached revision is an error, never a download.
- `embeddings` table (additive): `source_type, source_id, paper_id, start, end, model, dim,
  content_sha256, vector, created_at`, PK `(source_type, source_id, model)`.
- `kg.py index|index-status`, `retrieve --no-semantic`, `ask --no-semantic`,
  `index_semantic()`, `semantic_targets()`, `semantic_evidence()`,
  `reciprocal_rank_fusion()`; the extraction worker embeds the paper it just worked.
- `ui.py` — service card with model/coverage, corpus-panel line, **Index next batch** button,
  `via` (graph / text / semantic / combined) on every evidence card.
- `tests/test_kg_v8_semantic.py` — 14 tests, deterministic stand-in embedder, no torch needed.

### What is embedded, and what is not

Body sentences of 8+ words and ≤600 characters, excluding the reference list, sentences with a
layout whitespace run (>10 % of characters), the second occurrence of a repeated sentence (a
running header, or an abstract sentence repeated in the introduction), and table rows. Plus one
vector per claim whose span is not already such a sentence and that lies in the paper's body.

Not embedded: mentions (a name is not a statement), relations (a cue fragment is not one),
chunks (a chunk contains 30+ sentences; its nearest sentence is what can be cited), the
reference list, and the 304 claims the extractor took from bibliographies.

## 3. Corpus index — measured

| metric | value |
|---|---|
| vectors | **2,449** (2,252 sentences, 197 claim spans) |
| papers covered | 7/7 |
| body claims searchable | 499 of 507 (98.4 %) |
| stored claims | 811 (507 in the body; 304 in reference lists) |
| vector bytes / allocated table bytes | 3.76 MB / 7.6 MB (rowid-free PK index included) |
| graph file | 10.3 MB → 18.2 MB (of which 7.6 MB is the index) |
| cold index of the whole corpus | **118.8 s** (CPU, 2 threads) |
| second pass | **2.0 s**, `embedded: 0`, model not loaded |
| warm semantic query | 0.09–0.40 s (2,449 × 384 float32 full scan) |
| model load (first query / index) | 2.8 s, once per process |
| embedder child RSS | 325 MB |
| `integrity_check` | ok |

The 8 uncovered body claims are benchmark table rows (`MIMIC-III [47] 52.8 50.7 …`,
`KTO (λD = 0.75) 58.3 52.0 …`) and one 70-word table caption. A table row is a measurement,
not a statement, so it is deliberately not a vector.

## 4. Invariants verified on the copy

- `claims`, `claim_spans`, `mentions`, `relations`, `entities`, `papers`, `search` — row-for-row
  digests **identical** to production before and after migration and indexing.
- `migrate` on a fresh production copy adds the table and **0 rows** to any pre-existing table.
- Every one of the 2,449 vector hashes equals `sha256(canonical_text[start:end])`.
- 0 claims whose offsets stopped quoting their sentence.
- 0 duplicate `(source_type, source_id, model)` rows after repeated passes.

## 5. Incremental acceptance (fresh copy `/tmp/kg08/final.sqlite3`)

| step | result |
|---|---|
| `migrate` | 1.5 s, 811 claims, 0 vectors, 2,449 targets pending |
| `index` (cold) | 118.8 s, 2,449 embedded, 0 remaining |
| restart → `index-status` | 2.2 s, 2,449 vectors, 499/507 body claims |
| `index` again | 2.0 s, `embedded: 0` — no duplicate, no model load |
| integrate a new paper (`INC2`) | claims unchanged, existing 2,449 vectors untouched |
| `index INC2` | 6.9 s, 3 vectors; the new paper ranks first for its own paraphrase |
| delete half the vectors, kill `index` with SIGKILL at 9 s | 1,386 committed rows, `quick_check` ok, 1,066 pending |
| `index` (resume) | 57.6 s, embeds exactly the 1,066 missing, 0 duplicates, 811 claims intact |

## 6. Retrieval acceptance — real questions, both paths

Same copy, same model, same budget (6,000 chars). `lex` = pre-KG-08 ranking via
`retrieve(..., semantic=False)`; `sem` = fused lexical + semantic.

| # | question | lex valid cites | sem valid cites | lex unverified | sem unverified | lex retrieval | sem retrieval |
|---|---|---|---|---|---|---|---|
| 1 | How does FlashAttention reduce GPU memory requirements? | 5 | 3 | 0 | 0 | 4.09 s | 7.46 s |
| 2 | How can attention computation avoid allocating a quadratic intermediate matrix? | 5 | **6** | 2 | **0** | 0.36 s | 0.55 s |
| 3 | How does FlashAttention-2 improve GPU work distribution? | 5 | 3 | 0 | 0 | 2.41 s | 2.60 s |
| 4 | Which alignment methods avoid training an explicit reward model? | 3 | 3 | 0 | 0 | 22.1 s | 24.6 s |
| 5 | Which preference optimization method can learn from individually labelled desirable and undesirable outputs? | 0 | **2** | 0 | 0 | 5.05 s | 4.13 s |
| 6 | What scientific evidence is available for improving transformer computational efficiency? | 9 | 5 | 0 | 0 | 0.27 s | 0.49 s |
| 7 | Based on the available evidence, which inference optimizations might help a resource-constrained GPU? | 3 | **4** | 0 | 0 | 4.55 s | 4.80 s |
| 8 | What is the boiling point of benzene? | 0 | 0 | 0 | 0 | 0.10 s | 0.18 s |
| p1 | Which algorithm keeps attention memory linear by never materialising the full score matrix? | 1 | 1 | 0 | 0 | 0.44 s | 0.67 s |
| p2 | How can a model be aligned to human preferences without fitting a separate reward function? | 3 | 3 | 0 | 0 | 0.27 s | 0.47 s |
| p3 | What makes the second version of the IO-aware attention algorithm faster than the first? | 2 | 0 | 0 | 0 | 0.45 s | 0.65 s |
| **total** | | **36** | **30** | **2** | **0** | | |

`p1`–`p3` are the paraphrases (they never name the method the paper names). The semantic
path produced **no unverified citations** in any answer, and it found the KTO/KTO-vs-DPO
answer that the lexical path could not (q5: 0 → 2 validated citations; the KTO sentence
"if your preference data has … from a binary signal of whether an output is (un)desirable"
shares no content word with the question).

The unrelated question (q8) behaves as required: no semantic candidate clears the 0.65
cosine floor, retrieval returns only weak lexical matches, and the model answers
"MISSING EVIDENCE — the passages do not contain any information about the boiling point of
benzene" with zero citations, in both modes.

Weak spots, stated rather than hidden:

- q1, q3, q6 have fewer validated citations in semantic mode. The fused ranking inserts
  semantically-near sentences (e.g. the abstract's IO-aware claim) and, at a fixed 6,000-char
  budget, displaces some lexical hits the model had cited. The answer content is still
  attributed and unsupported sentences are still flagged — but the trade is real.
- p3 (the "second version" paraphrase) is not answered from either path: the sentence that
  states it ("Building on FlashAttention, we propose FlashAttention-2 with better parallelism
  and work partitioning") is indexed and scores 0.719, but does not clear the top-24 cut for
  that question's embedding. It is not a hallucination: the model reports MISSING EVIDENCE.
- q4 retrieval takes ~22 s in both modes. That is pre-existing entity-evidence FTS work on
  ambiguous seeds (`training`, `reward`, `model`), not the embedding path: semantic candidate
  retrieval for the same question is 0.39 s.

## 7. The 816 vs 811 claim counter

`claim_runs.claims` is a **tally of accepted extraction objects**, incremented per chunk
(`UPDATE claim_runs SET … claims=claims+?` in `extract_claims`) and summed by
`queue_summary`/`claim_runs`. `claims` is a **content-addressed table**: `claim_id =
sha256(paper, subject, predicate, object, value, baseline, role)` inserted with
`INSERT OR IGNORE`. Because chunks overlap by 64 words, the same statement can be accepted
from two chunks: one row, two `claim_spans`, two tallies. The difference is exactly that:

- `ARXIV:2307.08691` counter 34, stored 33
- `R030` counter 23, stored 22
- `X002` counter 536, stored 533

Two stored claims have two spans each (`T0++ (11B)` in X002, `each instance` in R030), so
`claim_spans` = 813 for 811 claims. Both numbers measure different things correctly; the
counter is "objects that passed validation", the table is "distinct statements".

## 8. Commands

```bash
KG_EMBED_PYTHON=/path/to/torch-venv/bin/python python3 kg.py migrate
KG_EMBED_PYTHON=... python3 kg.py index            # 2 min cold, 2 s warm, resumable
KG_EMBED_PYTHON=... python3 kg.py index-status     # model, coverage, pending
python3 kg.py retrieve "..." --no-semantic         # exactly the pre-KG-08 ranking
python3 ui.py                                      # card + Index next batch + `via`
```
