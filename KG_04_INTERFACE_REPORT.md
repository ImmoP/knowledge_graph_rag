# KG-04 — Local browser interface over `kg.py`

Executed against the real production graph **copy**, the **real** GLiNER2 server and the
**real** local model. Nothing below is projected.

## 0. What was built

`ui.py` — standard library only (`http.server`, `sqlite3`, `email`), imports `kg`. No new
dependency, no new schema, no second ingestion or retrieval path. Binds `127.0.0.1:8765`.

| Page element | Engine call |
|---|---|
| Service availability (GLiNER2, Ollama, SQLite) | `kg.check_gliner`, `/api/tags`, read-only `PRAGMA quick_check` |
| Graph statistics + per-paper | `kg.stats` |
| Paper library | `papers` table |
| Upload | `ui.validate_upload` → `kg.ingest_pdf` under one process writer lock |
| Question | `kg.answer` (hybrid retrieval + `validate_citations`) |
| Evidence cards | `kg.Evidence` spans, offsets, source |
| Entity search + exploration | `kg.resolve_entity`, `mentions`, `relations` |

## 1. Acceptance run

Copy at `/tmp/kg04/work.sqlite3`; repository graph sha256 `0349e6b0…` before and after.

| Step | Result |
|---|---|
| start interface | `http://127.0.0.1:8799`, 200 |
| existing papers | R030, X001, X002 listed |
| upload `/tmp/kto.pdf` (form) | 200, `INGESTED ARXIV:2402.01306`, 432 mentions, 7 relations, 49 chunks, 0 rejected, 8.6 s |
| real GLiNER2 | 4 label keys, offsets validated against chunk and canonical text |
| statistics | papers 3→4, mentions 3453→3885, relations 21→28, entities 1399→1581, cross-paper 39→44, FTS 14970→16040 |
| ask "How does KTO differ from DPO?" | 200, real `qwen3:4b-instruct` answer, 6 validated citations, 0 unverified, 20 evidence cards |
| evidence integrity | all 20 rendered passages equal `canonical[start:end]` verbatim; every `#evN` anchor resolves |
| repeat upload | `DUPLICATE_PDF`, statistics unchanged |
| restart (new process) | 4 papers and all counts persist; stored PDF and canonical text present in `KG_DATA_DIR` |

### Failure and edge paths

| Case | Observed |
|---|---|
| `.txt` upload / no `%PDF-` header / empty | 400, upload rejected, nothing written |
| file > 60 MB | rejected before extraction |
| GLiNER2 unreachable | 502, pinned restart command shown, counts unchanged |
| extraction refuses (`EMPTY_CANONICAL_PAGE`) | 502, counts unchanged, no stored file |
| LLM unreachable | 503, retrieval still rendered (18 cards) |
| question with no matching passage | insufficient-evidence banner, no model call |
| three concurrent uploads | all commit, `quick_check` ok, 8 papers, no corruption |
| missing database | reported "file not found", not created |
| SQLite health probe | read-only URI: never creates or migrates the file |

## 2. Source evidence semantics

- A citation is a link only if `(paper_id, start, end)` is in the retrieved set — the same
  rule `kg.validate_citations()` enforces; unverified ones stay `[UNVERIFIED CITATION]`.
- Each card shows paper id, title, exact passage, canonical offsets, retrieval origin, and
  a badge: **cited · reference validated** vs **retrieved · not cited**.
- The page states explicitly that a validated reference is not verified scientific support,
  that INFERENCES are the model's reasoning, and that extracted assertions are
  `UNVERIFIED_EXTRACTED`.

## 3. Checks

```
python3 -m pytest tests/test_kg_v1.py tests/test_kg_v2_ingest_pdf.py \
  tests/test_kg_v3_retrieval.py tests/test_kg_v4_ui.py -q
31 passed
```

Whole directory: `329 passed, 7 failed` — all failures in
`tests/test_v5_s3a_v3_a2_recovery_simulation.py`, a pre-existing registry manifest
sha256 pin unrelated to this work (fails without any KG-04 code).

## 4. Known limits

- Single operator, no authentication: localhost only; do not bind a public interface.
- One ingest at a time per process (module lock); cross-process writers rely on SQLite
  locking, as before.
- Answer synthesis quality is the local model's. Only the citation references are verified.
- No browser automation here: HTTP responses were fetched and their rendered text and spans
  asserted; the JS busy indicator is the only untested surface.
