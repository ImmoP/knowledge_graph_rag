# KG-07 — continuous scientific knowledge processing

Status: implemented and executed. Production `knowledge_graph.sqlite3` was **never written**:
sha256 `3bd72e1fcd1a47d2d70f435f6e80dcdb5db88cbf10599aab4d2da8caa807a812` before and after.
Every number below comes from a copy of that file, the real local GLiNER2 endpoint (not used
here) and the real local `qwen3:4b-instruct` on `<llm-host>:11434`.

## 1. Production readiness

| check | result |
|---|---|
| production graph readable, integrity ok | 7 papers, 6324 mentions, 72 relations, 21580 FTS rows, `quick_check`/`integrity_check` ok |
| backup while the file is in use | `python3 kg.py backup FILE` uses the SQLite backup API; the copy is logically identical to production (every table digest equal) and the production file's sha256 is unchanged |
| backup of an **unmigrated** graph | works and is readable: `backup` opens without migrating, so the one backup that matters most is never blocked by a schema check |
| migration is additive | `claims`, `claim_spans`, `claim_runs` created if absent; `claim_runs.attempts`/`next_attempt_at`/`worker` added with defaults. `papers`, `entities`, `mentions`, `relations`, `search` digests **identical** before and after (checked row-by-row on the copy) |
| migration on a copy | `/tmp/kg07/work.sqlite3`: 7 papers, 6324 mentions, 72 relations, 0 claims, 0 queue rows, `claim_evidence_mismatch: 0`, `quick_check: ok`, `integrity_check: ok` |
| citation offsets unchanged | no claim row existed to move; every pre-existing mention/relation offset is byte-identical, and every claim extracted later was re-checked against its canonical text (`claim_evidence_mismatch: 0`, and 0 invalid offsets among the 40 claims in the acceptance copy) |
| non-destructive failure | a migration is refused on a missing path (`REFUSED:GRAPH_NOT_FOUND`), and read commands plus `backup` refuse to run a migration at all (`REFUSED:SCHEMA_OUTDATED` with the exact command) |
| production activation | `python3 kg.py migrate` — one command, additive, idempotent; the operator decides when |

Restore: stop the interface and the worker, `cp backup.sqlite3 knowledge_graph.sqlite3`.

## 2. Queue

`claim_runs` was already one row per paper with `status`, the finished chunk indices, counts and
timestamps. It is now the queue; there is no second store, no Redis, no Celery.

| state | selected by worker | meaning |
|---|---|---|
| `PENDING` | yes | due |
| `RUNNING` | no | claimed; `worker` holds the pid |
| `PAUSED` | no | operator stopped it; finished chunks kept |
| `COMPLETE` | no | all chunks done; `enqueue_papers` returns it as `skipped_complete` |
| `FAILED` | no | 3 attempts used; `claims-retry` clears the count |

- **No duplicate job.** The claim is `UPDATE claim_runs SET status='RUNNING', worker=? WHERE
  paper_id=? AND status='PENDING'`; zero rows updated means someone else owns it (`TAKEN`).
- **No duplicate chunk.** A chunk's claims and its index in `done` commit together. Resume uses
  `done`, unchanged from KG-06; claim ids stay content-addressed, so a repeated chunk writes
  nothing.
- **Crash recovery.** `recover_stale_runs` reclaims a `RUNNING` row only when its recorded pid
  is gone (`PARTIAL`, the KG-06 spelling of a stopped run, is adopted). A restart while another
  worker is healthy leaves that claim alone — this was a real defect found during acceptance and
  is now covered by a test.
- **Bounded failure.** 120 s, 240 s backoff, `FAILED` with the reason on the third failure. A
  fourth attempt requires `claims-retry`.
- **One worker by default.** `claims-run` is one process; `--limit`, `--once` bound it, SIGTERM
  and Ctrl-C stop between chunks with the chunk in flight finished and committed.

## 3. Non-blocking ingestion

`ingest_pdf` writes the paper, mentions, relations and FTS rows in one transaction and then
queues `PENDING`; it never calls the extraction model. Measured on the copy: a paper is in the
library and answers `search-text` in the same request, with `claims=0`, and only the worker
adds claims. A failed extraction leaves the paper, its graph rows, its FTS rows and its earlier
claims untouched — demonstrated with an unreachable endpoint: all six table counts identical
before and after three failed attempts.

## 4. Local resources

- **One generation at a time.** A file lock beside the graph (`ollama.lock`) is taken per chunk.
  The worker takes it non-blocking and defers (`OLLAMA_BUSY`) if a question holds it;
  `answer()` takes it blocking, so a question waits at most for the chunk in flight and then
  runs alone. Verified live: a question asked during extraction answered in 31.8 s while the
  paper was `RUNNING`, and extraction advanced one chunk immediately afterwards.
- Measured per-chunk time on the acceptance paper: 15 logged chunks, mean 44.7 s, median 43 s,
  min 1 s (cached/short), max 116 s — consistent with KG-06's ~37 s and dominated by the model
  call. Table-heavy chunks are the long tail; KG-06's `SKIPPED_TABLE` rule is unchanged.
- Measured question latency while extraction was **active**: 28.2 s, 31.8 s. Idle: 10.6–45.3 s
  (answer length dominates). No model download, no training, no new model.

## 5. Interface

`/` now shows, for the whole corpus, chunks processed of total, claims stored, rejected objects
and the count per queue state; the library table shows per paper: intake (`integrated · pdf
stored` / `ingested · text only`), extraction state, finished/total chunks, claims, rejected
objects, last error, and **Schedule / Pause / Resume / Extract next chunk**. `/claims` shows the
same controls per paper next to the claim cards. `Extract next chunk` is one bounded
`worker_step`, the exact unit the worker runs. No new framework, no new dependency; standard
library only.

## 6. Acceptance — executed on a copy

Copy: `/tmp/kg07/acc.sqlite3`, made from the post-migration copy of production.

1. **Existing papers are eligible.** `claims-queue` scheduled all 7 papers, 814 chunks total.
2. **One real paper queued and processed.** `ARXIV:2307.08691` (29 chunks) → `COMPLETE` in
   29/29 chunks, **40 distinct claims stored, 44 extraction objects rejected**, all rejections carrying a
   reason (`SUBJECT_NOT_IN_EVIDENCE`, `BASELINE_NOT_IN_EVIDENCE`, `EVIDENCE_NOT_VERBATIM`,
   `VALUE_NOT_IN_EVIDENCE`, `SKIPPED_TABLE`).
3. **A question during processing.** `What speedup does FlashAttention-2 report over
   FlashAttention?` answered in 31.8 s while the paper was `RUNNING`, 1 validated citation, 19
   evidence passages; after extraction the same question retrieved newly extracted claim
   passages.
4. **Interrupt and resume.** `claims-pause` → worker stopped after the chunk in flight; the row
   stayed `PAUSED` across a full worker restart. `claims-resume` → the next run continued at
   chunk index 3, not 0 (`done` was `0,1,2`), and finished the paper.
5. **Restart preserves queue state.** Worker killed mid-chunk, restarted: `recovered 1
   interrupted run(s) to PENDING` and the run continued at the first unfinished chunk. A
   `PAUSED` row survived a restart unchanged; a second worker start did **not** touch a live
   claim.
6. **No chunk processed twice.** After `COMPLETE`: `enqueue_papers` → `skipped_complete`,
   `next_job` → `None`, claim count unchanged (40 rows; the run counter reads 41 because one
   content-addressed id was accepted twice in different chunks and stored once).
7. **New claims reach retrieval.** `kg.claim_evidence("What speedup does FlashAttention-2
   report?")` returns claims from this paper; `retrieve` returned 12 passages of which 4 were
   `source="claim"`; the A100 question answered with `[ARXIV:2307.08691:3223-3501]` — a span
   that exists only as an extracted claim.
8. **Failure damages nothing.** Three failed attempts on `http://127.0.0.1:1/api/chat`:
   `RETRY`, `RETRY`, `FAILED` with the reason; every table count identical; retrieval still
   returned 16 passages / 6 claim passages; 0 invalid claim offsets; `claims-retry` put it back
   in the queue at attempt 0.
9. **Offsets remain valid.** 0 of 40 claims had an evidence span that did not match its
   canonical text (whitespace-insensitive); pre-existing mention/relation offsets were never
   rewritten.

One real defect was found and fixed by the acceptance run: an earlier `recover_stale_runs`
reclaimed every `RUNNING` row, so starting a second worker while one was mid-chunk reset a live
claim. It now reclaims only rows whose pid is dead, with a test.

A retrieval ranking defect was also found and fixed: claims were ordered by document position,
so a question about "training speed on an A100" led with the paper's first comparison instead of
the claim stating 225 TFLOPs/s. Claims are now ordered by how many of the question's own terms
they state (and by asked-for role), which put the 225 claim first.

## 7. Limits

- Throughput is the local model: ~45 s/chunk mean here, so corpus-wide extraction of the 814
  known chunks is ≈ 10 h of wall clock. It is background work; questions stay responsive
  because of the lock, and the queue survives every restart.
- Table-only chunks remain skipped (KG-06 behaviour, unchanged and counted).
- Deterministic claim checks can still only disprove an attribution. The acceptance answer for
  the A100 question carried one genuine `[UNSUPPORTED: number absent from evidence]`: the model
  wrote "8×A100 80GB SXM GPUs", which the cited sentence does not state.
- Rejections are a third of the objects the model emits on these papers; that is the validation
  working, but it is also the ceiling on yield per chunk.
- One worker, one host, one generation at a time: no parallelism is attempted, by design for
  this machine.

## 8. Verification

```
python3 -m pytest tests/test_kg_v1.py tests/test_kg_v2_ingest_pdf.py \
  tests/test_kg_v3_retrieval.py tests/test_kg_v4_ui.py tests/test_kg_v6_claims.py \
  tests/test_kg_v7_queue.py tests/test_kg_v7_ui.py -q
53 passed in 57.23s
```

10 of those are new: queue selection and idempotence, pause/resume without re-asking, crash
recovery by dead pid only, bounded retry and failure isolation, ingestion queuing rather than
extracting, corpus summary, non-blocking library rendering, and the four UI controls.
