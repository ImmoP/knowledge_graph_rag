# KG-01 — Incremental Scientific Knowledge Graph (working MVP)

Status: **working, verified end to end on the three admitted development documents**
(R030, X001, X002). Everything below is an executed result, not a projection.

## 1. Reused existing components

Nothing was re-extracted and no model was called. The implementation consumes frozen
artifacts already in the repository:

| Stage | Reused artifact | What it contributes |
|---|---|---|
| Canonical text | `FOUNDATIONAL_AI_V5_DEV_CANONICAL_TEXT_V1/R030.txt` | exact offsets for R030 (SHA-verified per ingest) |
| Canonical text | `A6_S6A_.../canonical_text/X001.txt`, `X002.txt` | exact offsets for X001/X002 |
| Entity extraction (R030) | `FOUNDATIONAL_AI_V5_DEV_GLINER_CANDIDATES_V2.jsonl` | GLiNER2 typed candidate rows with `start`/`end`/confidence |
| Entity extraction (X001) | `A6S6I_X001_T1_CANDIDATE_VIEWS_RECOVERED_V1.json` (`views.UNION`) | weak-label typed spans; offsets byte-identical to canonical text |
| Entity extraction (X002) | `A6S6J_X002_T1_CANDIDATE_VIEWS_V1.json` (`views.UNION`) | same |
| Document identity | canonical text SHA-256 | stable paper identity, dedup key |

Rejected as *not* usable as-is: `FOUNDATIONAL_AI_V5_DEV_CHUNKS_V1.jsonl` (chunk geometry,
not entity evidence) and the GLiNER server runtimes (`gliner2`/`torch` are not installed in
this environment, and re-running them would violate the no-new-extraction scope).

Pre-flight verification of the reused data (executed):

- R030: 497 candidate rows, all 497 slices match the canonical text verbatim.
- X001: 563 union rows, first 200 slices verbatim.
- X002: 2541 union rows, first 200 slices verbatim; canonical SHA matches the record in the
  view file for both X001 and X002.

## 2. Files created

| File | Purpose |
|---|---|
| `kg.py` | schema, ingestion, relation extraction, CLI (the whole MVP) |
| `tests/test_kg_v1.py` | 7 checks: idempotency, offset integrity, cue-based relations, resolution, stats |
| `PROJECT_GOAL.md` | established from the confirmed objective (file was absent) |
| `KG_01_IMPLEMENTATION_REPORT.md` | this report |
| `knowledge_graph.sqlite3` | the persistent graph (generated) |

## 3. Schema

SQLite, single file, incremental by construction.

```
papers   (paper_id, title, canonical_sha256, canonical_path, chars, extraction, assertion_status, ingested_at)
entities (entity_id, norm_surface, type)                        UNIQUE(norm_surface, type)
mentions (mention_id, paper_id, entity_id, surface, type, start, end, confidence)
                                                                UNIQUE(paper_id, start, end, type)
relations(relation_id, paper_id, subject_mention_id, predicate, object_mention_id,
          cue, evidence_start, evidence_end, evidence_text, assertion_status)
```

Design decisions that carry the acceptance criteria:

- **Stable ids** — `entity_id = sha256(norm_surface, type)`, `paper_id = source_id`,
  `mention_id = sha256(paper_id, type, start, end)`. Re-ingest recreates the same ids, so
  `INSERT OR IGNORE` is the idempotency mechanism; no delete-and-rebuild.
- **Conservative resolution** — identity is whitespace-collapse + case-fold + trailing
  `.,;:` strip only. Brackets are deliberately kept: stripping them corrupts parenthetical
  names (`GPT-NeoX (20B)` → `gpt-neox (20b`). A surface under two types yields two
  entities; nothing is merged on string similarity.
- **Provenance** — every mention and every relation stores exact `[start, end)` offsets
  into the canonical text, and relations additionally store the containing sentence text.
- **Honesty** — every extracted assertion is `UNVERIFIED_EXTRACTED`; the schema has no place
  to declare something a fact.

## 4. Relation extraction (Task 4)

A minimal, cue-grounded path. Predicate vocabulary: `TRAINED_ON`, `EVALUATED_ON`, `USES`.

An edge is emitted only when **all** hold: two mentions inside one sentence; the earlier
mention is the subject and the later one the object; an explicit cue phrase
(`trained on/with/using`, `evaluat*/assess*/benchmark*/test* on/against/with`,
`uses/using/leverage*/employ*`) sits in the text between them; the gap is ≤ 120 chars; and
no column gutter (`\S {3,}\S`) lies between them. Sentences longer than 600 chars are
skipped — they are table rows or merged two-column runs where reading order is not evidence.

Consequence: co-occurrence alone never creates an edge. A sentence with mentions but no cue
contributes nothing, which is why the relation count (21) is far below the mention count
(3453). That is intended, not a defect.

Measured false positives found and fixed during acceptance (both were real artifacts in the
data, not test cases): a 3007-char X001 table window, and an R030 two-column merge where a
gutter sat between `GPT-3` and `PaLM`. After the guards, both are gone; `OPT-175B`/`AdamW`
and `PaLM`/`Davinci` in single-column prose survive.

## 5. Executable commands

```bash
cd /path/to/foundational-ai-v5

python3 kg.py ingest R030              # one paper
python3 kg.py ingest X001 X002         # several, sequentially, same db
python3 kg.py stats                    # graph statistics
python3 kg.py papers                   # list integrated papers
python3 kg.py search pile              # entity search
python3 kg.py neighbors "The Pile"     # connected entities, both directions
python3 kg.py papers-for "the pile"    # papers mentioning an entity
python3 kg.py paths "GPT-NeoX (20B)" --depth 2
python3 kg.py cross-paper              # entities present in ≥2 papers
python3 kg.py evidence R030 129878 130082   # evidence + original offsets

python3 -m pytest tests/test_kg_v1.py -q    # 7 passed
```

## 6. Actual acceptance results (real documents, not synthetic)

Fresh database, papers ingested sequentially.

| Step | Action | papers | entities | mentions | relations | cross-paper entities |
|---|---|---|---|---|---|---|
| 1–2 | ingest R030 | 1 | 274 | 483 | 2 | 0 |
| 3–4 | ingest X001 | 2 | 442 | 1031 | 4 | 10 |
| 5–6 | ingest X002 | 3 | 1399 | 3453 | 21 | 39 |
| 7–8 | re-ingest X001 | 3 | 1399 | 3453 | 21 | 39 |
| 9–10 | restart (new process) | 3 | 1399 | 3453 | 21 | 39 |

- **Preservation**: after X001, R030's mention and relation rows are identical to the
  snapshot taken after step 2 (compared row by row).
- **Idempotency**: step 7–8 changed no count. Duplicate audit: 0 duplicate papers by SHA,
  0 duplicate mentions, 0 orphan mentions, 0 relations without evidence text.
- **Persistence**: step 9–10 is a separate process opening the same file.

Per-paper detail after completion:

```
R030  134878 chars  GLINER2_CANDIDATE_V2   mentions= 483 relations= 2
X001  245126 chars  WEAK_LABEL_UNION_V1    mentions= 548 relations= 2
X002  794984 chars  WEAK_LABEL_UNION_V1    mentions=2422 relations=17
```

## 7. Example cross-paper queries (actual output)

Same entity across three papers:

```
$ python3 kg.py papers-for "the pile"
== the pile [dataset]
   R030  mentions=   2  OPT: Open Pre-trained Transformer Language Models
   X001  mentions=  12  The Pile: An 800GB Dataset of Diverse Text for Language Mode
   X002  mentions=  15  Published in Transactions on Machine Learning Research (08/2
```

Graph traversal across papers, both directions:

```
$ python3 kg.py paths "GPT-NeoX (20B)" --depth 2
== gpt-neox (20b): gpt-neox (20b) -[TRAINED_ON]-> the pile (X002)
== gpt-neox (20b): gpt-neox (20b) -[TRAINED_ON]-> the pile (X002) | the pile <-[TRAINED_ON]- gpt-j (6b) (X002)
```

Evidence with original offsets and source text:

```
$ python3 kg.py evidence R030 129878 130082
mention  'OPT-175B' [dataset] 130004-130012
mention  'AdamW' [method] 130030-130035
relation 'OPT-175B' -[TRAINED_ON]-> 'AdamW' 129878-130082
  • Information about training algorithms, parameters, fairness constraints or other applied
  approaches, and features: OPT-175B was trained with AdamW for parameter sizes from 125M
  to 175B.
```

## 8. Real-document vs synthetic

- Real: all ingestion, all statistics, all relations, all queries above. The papers are the
  actual R030/X001/X002 canonical texts with pre-existing extractions.
- Synthetic: none. No fixture text was ingested; `tests/test_kg_v1.py` asserts over the real
  graph it builds from the three documents.

## 9. Remaining product-level blockers

1. **Relation recall is low (21 edges over 3453 mentions).** The cue-based extractor is
   deliberately precise, and it only fires when both endpoints are already detected
   mentions within 120 characters. This is a limit of the current extraction baseline, not
   of the graph. The next real gain is not more patterns but span recall on the entity side.
2. **Relation extraction is English-cue and single-sentence.** Cross-sentence and
   anaphoric statements ("such models…", "it…") produce no edge. A relation-LLM over the
   stored evidence windows is the obvious upgrade, but no local model with that capability
   is installed and cloud calls are out of scope, so it was not attempted.
3. **No claim-level records.** The schema stores typed relations with evidence, not
   free-standing scientific claims with conditions/qualifiers. Claims need a relation
   vocabulary plus a generation step that does not exist locally yet.
4. **Entity typing is inherited, not verified.** `PaLM` arrives from the frozen GLiNER2 rows
   as both `dataset` and `method`, which correctly yields two entities, but the types are
   the extractor's and are wrong in at least one case. The graph stores what the extractor
   said and does not pretend otherwise, but downstream answers must not trust types blindly.
5. **No semantic retrieval.** Query is exact-normalised-surface plus graph traversal. There
   is no embedding index, so paraphrases ("Pile dataset" vs "the Pile") miss. `--db` allows
   multiple graphs but there is no cross-database query.
6. **Weak-label provenance differs per paper.** R030 has confidence scores; X001/X002 are
   experimental weak labels with no confidence. The schema exposes this via
   `papers.extraction` and nullable `confidence` rather than flattening the difference.

## 10. Minimal next step toward GraphRAG

Build the retrieval half on top of the existing evidence table, no new model required:

1. Add a **FTS5 index** over `relations.evidence_text` and `mentions.surface` (SQLite's
   built-in full-text search, one `CREATE VIRTUAL TABLE` plus triggers).
2. Add **`kg.py ask "<question>"`** that (a) resolves mentions in the question against
   `entities`, (b) collects their k-hop evidence windows via the existing traversal, (c)
   returns the ranked evidence passages with `paper_id` and offsets as the context block.
3. Feed that context block to whatever LLM is available locally, with the invariant that
   every sentence in the answer must cite `(paper_id, start, end)`; anything uncited is
   flagged unsupported.

That turns the current graph into a retrieval substrate whose every passage is already
traceable to a source offset — which is exactly what the missing GraphRAG layer needs.
