# KG-10 — Local CPU GLiNER2 migration

Decision: **LOCAL_GLINER_ACTIVATED**. The MacBook Air serves the frozen extractor on
`127.0.0.1:8001`; the GPU host remains an explicit fallback and Ollama was not touched.

## Configuration actually in use

| Item | Value | Source |
|---|---|---|
| Model | `fastino/gliner2.5-base-v1` | `kg.py:GLINER_MODEL`, freeze V2 |
| Revision | `54785d51df8d86a0d8f2eb212fec15871aad2c4d` | snapshot dir, `config.json` sha256 `d6b515c2…`, `tokenizer_config.json` sha256 `0bf3ea08…` — both equal the frozen values |
| Labels | `method`, `dataset`, `task`, `metric` | freeze V2, unchanged |
| Thresholds | internal 0.5, post-filter floor 0.75 | freeze V2, unchanged |
| Contract | `POST {"text"}` → `{"entities": {label: [{text, confidence, start, end}]}}`, Python char offsets | unchanged |
| Chunking | 384/64/320 word tokens | unchanged |
| Verifier | `DISABLED` | unchanged |
| Endpoint | `http://127.0.0.1:8001/extract` (`KG_GLINER_URL` overrides) | `kg.py` |

Runtime (`.venv-gliner`, Python 3.11.15, isolated from BGE and the base Python):

```
torch 2.2.2 (CPU, last Intel-macOS x86_64 wheel)
numpy 1.26.4, gliner2 2.0.0, transformers 4.57.6,
fastapi 0.168.0, uvicorn 0.56.0, protobuf, sentencepiece, peft 0.22.0
```

Hardware: MacBookAir9,1 — Intel Core i5 (4 physical/8 logical), 8 GB RAM, 89 GB free disk,
macOS 24.6.0 (Ventura-era), x86_64. Two inference threads requested and reported by
`/health`. Model weights: 747 MB in `<model-cache>` (downloaded once, pinned by
revision, never in the repository).

The frozen `server-neutral.py` was not present on this Mac (only the GPU host has it), so
`gliner_server.py` reimplements exactly the frozen contract using the same `gliner2`
`extract_entities(..., threshold=0.5, include_spans=True, include_confidence=True)` call and
the same 0.75 post-filter, and additionally rejects out-of-bounds or text-mismatched spans
(the GPU server's job is done by `kg.py`'s existing validation anyway).

## CPU measurements

Load and memory, measured with `ps`/`vm_stat`, server alone:

| Metric | Value |
|---|---|
| Model load | 18.2 s first run, 14.0 s / 16.2 s / 19.9 s across restarts (page cache warm) |
| Idle RSS | 1,243 MB after load; ~1.07–1.24 GB between requests |
| Peak RSS during inference | 1,273 MB (delta +30 MB) |
| Additional GLiNER RSS | ~1.1–1.3 GB — **below the 2 GB target** |
| Swap during repeated inference | 1,195 MB used before and after 8 calls; unchanged after 20 s idle |
| Memory free percentage | 61–67 % throughout; no sustained pressure, no swap growth |

Latency, 15-chunk stratified sample (normal prose, methods, datasets, tasks, metrics,
formula-heavy passages) from `FOUNDATIONAL_AI_V5_DEV_CHUNKS_V1.jsonl` (V5_DEV partition only;
no holdout, no X003/X004):

| Metric | Value |
|---|---|
| Cold first chunk | 2.55 s |
| Warm mean | 2.43 s |
| Warm median | 2.42 s |
| Warm maximum | 2.66 s |
| Per character | 1.09 ms |
| Repeat run, 3,000-char chunk | 1.70–2.06 s over 8 calls |

Mean warm latency is **below the 3 s target**. Chunks are 384 GLiNER word tokens (≈2–5 k
characters), so a 50-chunk paper costs ≈2 min of extraction, against ≈75 s end-to-end
measured for a real 10-page PDF.

## CPU vs GPU extraction quality

Compared against the frozen GPU outputs in
`FOUNDATIONAL_AI_V5_DEV_GLINER_CHUNK_RESULTS_V2.jsonl` (same text, same labels, same
thresholds; the GPU endpoint itself is unreachable — that host offline on the private network, port
8001 refused, so the stored results are the reference).

| Sample | Chunks | Span/type pairs (GPU = CPU) | CPU-only | GPU-only | Max confidence delta |
|---|---|---|---|---|---|
| Stratified | 15 | 136 / 136 | 0 | 0 | 2.6e-6 |
| Random (seeded) | 200 | 2,247 / 2,247 | 0 | 0 | 0.0–2.6e-6 |

Span sets, types and order-sensitive pairings are identical; confidence differences are
floating-point noise from CPU vs CUDA kernels, far below any threshold boundary (closest
observed confidence to the 0.75 floor stayed above it in both runs). No material
degradation.

## Coexistence and ingestion (on a copy, not the production graph)

Production graph `knowledge_graph.sqlite3` sha256 `e10ba9b67f1d…` byte-identical before and
after all acceptance work (`git`-tracked files unchanged apart from the ones in this
commit). Work happened on `/tmp/kgl/work.sqlite3`, `/tmp/kgl/coexist.sqlite3` copies.

- GLiNER local + BGE embeddings (`KG_EMBED_PYTHON=~/.venvs/a6s5a/bin/python`) + SQLite
  + `ui.py` on `127.0.0.1:8799` ran together.
- CLI ingestion `FOUNDATIONAL_AI_100_RAW_V1/V5_DEV/R022.pdf`: exit 0, 61 s,
  `ARXIV:1511.01432`, 321 mentions, 8 relations, 20 chunks, 0 rejected spans;
  321/321 mention offsets verbatim against the canonical text; canonical sha256 verified;
  FTS rows 808; `claim_runs` `PENDING` (queued for Ollama, never run here);
  `integrity_check` and `quick_check` both ok.
- Interface ingestion of `P047.pdf`: HTTP 200, 74 s, `ARXIV:1409.3215`, 276 mentions,
  5 relations, 22 chunks, 0 rejected; 276/276 offsets verbatim; 736 FTS rows; claims
  `PENDING`; duplicate re-upload answered `DUPLICATE_PDF` with unchanged statistics.
- Semantic indexing of both papers with the existing BGE runtime: 130 and 140 vectors,
  `remaining: 0`, independent of Ollama.
- Localhost-only: `lsof` shows `127.0.0.1:8001 (LISTEN)` and no other socket in the server
  process; 20 `POST /extract` lines in the local server's log, none from the remote host.
- Remote-unavailable test (remote service not stopped, just unreachable from here):
  `KG_GLINER_URL=http://<gpu-host>:8001/extract python3 kg.py ingest-pdf …` exits 2
  with `GLINER_SERVER_UNREACHABLE`, the pinned fallback-host restart steps and the local-run
  hint; graph unchanged (7 papers).
- UI page with the local server stopped: HTTP 200, service panel reports GLiNER
  unreachable plus the local start command; no crash.

## Decision against the targets

| Target | Result |
|---|---|
| Additional GLiNER RSS preferably < 2 GB | ~1.1–1.3 GB — met |
| Mean warm latency preferably < 3 s/chunk | 2.43 s (max 2.66 s) — met |
| No sustained memory pressure or growing swap | swap flat across 8 sequential inferences; 61–67 % free — met |
| No crashes/OOM | none across ~265 inferences and two full ingestions — met |
| No material span/type degradation | 0 differing pairs in 2,383 compared — met |
| Offset and ingestion checks pass | 0 rejected spans, all offsets verbatim, integrity ok — met |

## Commands

```bash
# start local GLiNER (repository root; ~17 s to load)
GLINER_MODEL_DIR=<model-cache>/hub/models--fastino--gliner2.5-base-v1/snapshots/54785d51df8d86a0d8f2eb212fec15871aad2c4d \
  .venv-gliner/bin/python gliner_server.py &

# health
curl -s http://127.0.0.1:8001/health

# KG worker (claims queued for Ollama on the GPU host)
KG_EMBED_PYTHON=~/.venvs/a6s5a/bin/python python3 kg.py claims-run

# interface
python3 ui.py

# stop local GLiNER
pkill -f gliner_server.py

# back to the Parrot GPU endpoint
export KG_GLINER_URL=http://<gpu-host>:8001/extract
```

## Rollback

1. `export KG_GLINER_URL=http://<gpu-host>:8001/extract` (or `python3 ui.py --gliner
   http://<gpu-host>:8001/extract`), or revert `GLINER_ENDPOINT` to the remote URL in
   `kg.py`.
2. Start the GPU host's `server-neutral` with the pinned steps in
   `A6_S6B_EXECUTION_READINESS_V1/A6S6B_GLINER_RESTORE_COMMANDS_V1.json`.
3. Nothing else needs undoing: no graph row, no existing extraction, no embedding and no
   Ollama configuration was changed. Papers already extracted locally keep their
   `provenance.endpoint = http://127.0.0.1:8001/extract`; re-ingesting them is neither
   needed nor done.

## Limits

- the GPU host was offline during acceptance, so CPU/GPU comparison uses the frozen GPU chunk
  results instead of a live side-by-side call. Same model revision and thresholds, so the
  comparison is contract-identical, but it is a stored reference.
- Two inference threads were requested; macOS/libomp may still use more CPU threads for
  vectorised kernels. Latency measured above already reflects that.
- The `gliner2` 2.0.0 code path warns that `peft`/`transformers` are newer/older than
  recommended and falls back from `sdpa` to `eager` attention on this CPU build; both are
  warnings only, and extraction output matches the GPU reference bit-for-bit on span/type.
