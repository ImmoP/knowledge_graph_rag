# KG-02 — Automatic incremental paper ingestion

Status: **implemented and verified**, with one operator action outstanding: the frozen GLiNER2
serving process on the GPU host is not running, so **real-document acceptance was not executed
against the real model**. It was executed end to end on a real, previously unprocessed PDF
with the HTTP inference step substituted. Section 6 is explicit about the boundary.

## 1. What was reused, not rebuilt

| Stage | Component | Source of truth |
|---|---|---|
| Canonical text | `pdftotext -layout` per page, NFC, LF, no form feed, rstrip, strip outer blanks, pages joined with `\n\n` | `build_v5_dev_canonical_text_v1.py` (frozen policy), `prepare_a6_s6a_v1.py` |
| OCR fallback | `pdftoppm -r 300 -gray -png` + `tesseract --psm 3 -l eng` | same frozen policy, OCR branch |
| Chunking | 384/64/320 GLiNER2 whitespace word tokens, character offsets, no normalisation | `FOUNDATIONAL_AI_V5_DEV_CHUNKING_POLICY_V1.json`, `build_v5_dev_chunks_v1.py` |
| Extraction | `POST {"text"}` → `{"entities": {method,dataset,task,metric: [{text,confidence,start,end}]}}`, floor 0.75 | `run_v5_dev_gliner_candidates_v2.py`, `..._RUNTIME_FREEZE_V2.json` |
| Offset validation | local span == chunk text **and** canonical text at the same offsets | same runner |
| Graph + resolution + relations | `kg.py` KG-01 schema and code path | `KG_01_IMPLEMENTATION_REPORT.md` |

Those two original scripts execute on import (they freeze policy and generate outputs), so
their exact constants and functions are carried into `kg.py` rather than imported.
Fidelity was *measured*, not assumed (section 4).

The trained span verifier stays unused; each ingested paper's `provenance.verifier` reads
`"DISABLED"`.

## 2. Files changed

| File | Change |
|---|---|
| `kg.py` | `ingest-pdf` command: canonicalisation, OCR fallback, chunker, GLiNER client, span validation, `integrate()` transaction shared with the frozen path, `papers`/`stats` extended |
| `tests/test_kg_v2_ingest_pdf.py` | 6 checks over a real generated PDF with a frozen-contract server double |
| `README.md` | new: install, commands, guarantees, operator startup command |
| `PROJECT_GOAL.md` | delivered-functionality section (acceptance criteria untouched) |
| `KG_02_INGESTION_REPORT.md` | this file |

Schema change is additive: `papers.pdf_sha256`, `papers.pdf_path`, `papers.provenance`, plus
a unique index on `pdf_sha256`. `connect()` migrates an existing KG-01 database in place;
the three baseline papers keep `pdf_sha256 = NULL`.

## 3. Pipeline as executed

`python3 kg.py ingest-pdf <pdf>`:

1. `pdfinfo` page count; SHA-256 of the PDF.
2. **Duplicate check before any expensive work** — same `pdf_sha256` →
   `DUPLICATE_PDF`, no writes; same canonical hash → `DUPLICATE_TEXT`.
3. Canonical text per page; OCR only when the text layer yields <100 non-space chars/page.
4. Empty canonical page → hard failure.
5. Identity: `ARXIV:<id>` from the page-1 arXiv stamp, else `PDF:<sha prefix>`. An arXiv id
   already integrated with different text is refused rather than silently replaced.
6. Reachability probe → on failure, `EXTRACTION_FAILED` with the pinned restart commands,
   exit 2, zero writes.
7. Chunk, POST each chunk, validate every returned span against chunk **and** canonical
   text; malformed entities and contract violations are fatal, unverifiable spans are
   counted and dropped.
8. Overlapping chunks deduplicated by `(type, start, end)`, highest confidence kept, then
   the same non-overlap rule as KG-01.
9. Zero surviving mentions → `REFUSED:NO_ENTITIES_EXTRACTED` (an extraction failure is never
   recorded as an empty document).
10. Relations by the unchanged cue-grounded extractor.
11. PDF + canonical text written under `ingested_pdfs/`, `ingested_canonical_text/`.
12. **One transaction**: paper row (hashes, paths, provenance) + entities + mentions +
    relations.

## 4. Fidelity checks actually run

- Carried chunker vs frozen chunks for R030: 60/60 rows byte-identical (`start_char`,
  `end_char`, `text`).
- Carried canonicalisation vs frozen canonical text, from the raw PDFs: X001 (39 pages,
  245 126 chars) identical SHA; X002 (162 pages, 794 984 chars) identical SHA.
- OCR branch forced via a stubbed page reader: `TESSERACT_OCR` selected, joined per the
  frozen page-separator rule.
- `python3 -m pytest tests/test_kg_v1.py tests/test_kg_v2_ingest_pdf.py -q` → 13 passed.

## 5. Failure paths exercised

| Case | Result |
|---|---|
| Missing file | `REFUSED:PDF_NOT_FOUND`, exit 1 |
| Not a PDF | `REFUSED:PDFINFO_FAILED`, exit 1 |
| Server down | `GLINER_SERVER_UNREACHABLE` + pinned `uvicorn server-neutral:app` command, exit 2, DB hash unchanged |
| Every span offset-shifted | `REFUSED:NO_ENTITIES_EXTRACTED`, counts unchanged |
| Confidence below 0.75 | `GLINER_CONTRACT_BELOW_FLOOR`, counts unchanged |
| Different label set | `GLINER_LABEL_SET_CHANGED`, counts unchanged |
| Same PDF twice | `DUPLICATE_PDF`, `changed: false`, counts unchanged |
| OCR-only source | `TESSERACT_OCR` engine, offsets still verbatim |

## 6. Real-document acceptance — what was and was not executed

**Executed, real PDF.** `arXiv:2402.01306v1`, *KTO: Model Alignment as Prospect Theoretic
Optimization* (18 pages, 1 055 023 bytes, CC BY-SA 4.0). Verified absent from every frozen
set: no record in `FOUNDATIONAL_AI_100_FINAL_V2.json`, the raw acquisition set, the frozen
canonical texts, or any exploratory-corpus record; the repo contains no mention of the id or
title. Run on a **copy** of the graph (`/tmp/kg_acc/work.sqlite3`); the repository graph was
left byte-identical.

| Step | papers | entities | mentions | relations | cross-paper |
|---|---|---|---|---|---|
| baseline copy | 3 | 1399 | 3453 | 21 | 39 |
| after `ingest-pdf` | 4 | 1408 | 3928 | 22 | 89 |
| duplicate import | 4 | 1408 | 3928 | 22 | 89 |
| separate connection (restart) | 4 | 1408 | 3928 | 22 | 89 |

- Paper row: `ARXIV:2402.01306`, 92 366 chars, `GLINER2_LIVE_V1`, PDF bytes stored and
  hash-verified, provenance JSON present.
- All 475 mentions verified verbatim against the stored canonical text; 0 rejected spans.
- 241 mentions resolved onto entities that already existed (reuse); 9 entities were new.
- R030's mention count unchanged; the three baseline papers remain queryable.
- New traceable relation: `KTO -[USES]-> DPO`, evidence `82147-82292`, text
  "KTO We use a β = 0.1 … the same setting as for DPO".
- `papers-for "advances in neural information pro"` returns the new paper and R030;
  `evidence` prints both mentions with exact offsets.

**Not executed: the real GLiNER2 model.** The host the GPU host is back on the private network
(`tailscale ping` answers) but ports 8001, 8002 and 22 all refuse connections: no serving
process exists. Starting one is impossible from this Mac, and the repository explicitly
rejects standing up a second runtime under a new identity. In the run above the HTTP peer was
a local server speaking the identical contract (substring spans at true offsets, confidence
0.82 ≥ floor); **canonicalisation, chunking, validation, resolution, relations, transactions,
persistence and every query were the production code path**. Entity counts and relation
recall from that run are therefore not a measurement of GLiNER2 quality.

**Operator action** (from `A6_S6B_EXECUTION_READINESS_V1/A6S6B_GLINER_RESTORE_COMMANDS_V1.json`,
on the GPU host):

```bash
cd <remote>:~/gliner25-test
nohup .venv/bin/python .venv/bin/uvicorn server-neutral:app --host <gpu-host> --port 8001 \
  >> <remote>:uvicorn-8001.log 2>&1 &
sleep 20; ss -ltnp | grep ':8001'
```

Verify with the frozen contract probe:

```bash
curl -sS -m 10 -X POST -H 'Content-Type: application/json' \
  -d '{"text":"BERT is a transformer model introduced by Google."}' \
  http://<gpu-host>:8001/extract
```

Then, on the acceptance copy:

```bash
cp knowledge_graph.sqlite3 /tmp/kg_acc/work.sqlite3
python3 kg.py --db /tmp/kg_acc/work.sqlite3 ingest-pdf /tmp/kto.pdf
```

Expect the same structure as section 6 with `"status": "INGESTED"` and GLiNER2's own entity
counts.

## 7. Known limits (not fixed here)

- Relation recall stays low: cue-based, single-sentence, both endpoints already detected.
  The new paper produced one relation for that reason, not because of a pipeline defect.
- Entity types are the extractor's. The stand-in run surfaced the pre-existing typing noise
  in the baseline graph (`arxiv` and `appendix a` typed `dataset`), which is inherited, not
  introduced.
- `ingested_pdfs/` stores a copy of each PDF; no compression or retention policy.
- One process at a time on a graph file; SQLite locking is the only concurrency control.
- OCR pages are processed page by page without a dehyphenation pass, matching policy.
