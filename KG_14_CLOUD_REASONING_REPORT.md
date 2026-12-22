# KG-14 — optional cloud reasoning backend: implementation and acceptance report

Scope: an optional Ollama Cloud synthesis backend over the existing `llm_chat` seam for
Reasoning and Solve, with exact-payload approval, cost/privacy bounds and unchanged local
retrieval, GLiNER2, embeddings, claim extraction and persistent graph storage. Local is the
default and never falls back to cloud.

## 1. What changed

- **`kg.py` configuration.** Added `KG_REASON_BACKEND` (`local` default / `cloud`),
  `KG_CLOUD_LLM_URL`, `KG_CLOUD_LLM_MODEL`, `KG_CLOUD_LLM_API_KEY`,
  `KG_CLOUD_LLM_TIMEOUT`, `KG_CLOUD_LLM_MAX_CALLS`, `KG_CLOUD_LLM_MAX_TOKENS`. No credential
  is compiled in; `config_report()` reports only whether a key is configured, and secret ambient
  overrides are redacted.
- **Shared chat seam.** `chat_payload()` builds the exact request body once; `llm_chat()` sends
  it with an optional `Authorization: Bearer` header for a cloud call and captures model,
  latency and provider token counts. A cloud key is never written to results, errors, logs or
  the UI.
- **Per-payload approval.** `synthesis_chat()` is the single path for local and cloud synthesis.
  A cloud call requires (a) a configured key, (b) a call under `KG_CLOUD_LLM_MAX_CALLS`, (c) an
  approval callback matching the exact payload SHA-256 and (d) the cloud timeout. Without
  approval it raises `ApprovalRequired` with the exact payload, endpoint, model, byte size and
  hash; nothing is transmitted. A different payload (for example a Solve refinement) needs its
  own approval. An exact payload already approved and sent in the process is replayed from an
  in-process cache rather than re-uploaded.
- **Prepare/finish split.** `prepare_answer()` and `prepare_reason()` run the same local
  retrieval, planning, claim checks and calculations and produce the exact synthesis messages
  once. The UI stores that prepared payload with its approval hash, so approving it sends
  exactly the shown payload without a second planning retrieval. `reason()` and `solve()` accept
  `backend`, `approve`, `cloud_budget` and `prepared`; the plan call remains local, so the plan
  payload is not transmitted.
- **UI.** The Ask form has **Reasoning backend: Local / Cloud** for Reasoning and Solve. Cloud
  first renders the question, exact evidence messages, JSON body (credential excluded),
  endpoint, model, payload size and SHA-256, with an approval form. A wrong/stale hash shows a
  changed-payload warning and transmits nothing. Results show backend, model, latency and token
  usage. Solve marks cloud and local unavailability separately.
- **CLI.** `reason` and `solve` accept `--backend {local,cloud}` and `--approve-payload <sha256>`.
  Without approval a cloud invocation prints the exact payload disclosure and exits `3`; with
  an interactive terminal it asks for `yes` after printing it. `ask` remains the unchanged local
  fast path.
- **Bounds and privacy.** Only the synthesis messages (question + prompt + retrieved passages)
  are transmitted: no full document, database, stored claims, prompt plan call or credential in
  the payload. Cloud calls are bounded per run by call count, completion tokens (`num_predict`
  default 4096, env-configurable) and `KG_CLOUD_LLM_TIMEOUT`. Provider HTTP errors, timeouts and
  missing credentials raise `ExtractionError` without touching the graph.

## 2. End-to-end acceptance

Executed on a temporary copy of the production graph outside the repository. The
repository/production graph was not migrated or written: its SHA-256 was verified unchanged
before and after the runs (value omitted from publication; the copy was unchanged too). Local
acceptance used a temporary local Ollama server serving the existing
`qwen3:4b-instruct-2507-q4_K_M` snapshot; cloud acceptance used the real Ollama Cloud endpoint
`https://ollama.com/api/chat` and model `deepseek-v4.1-flash:1214`.

| Check | Result |
|---|---|
| Local mode without cloud credentials | `kg.py config` reported `cloud_llm_key_configured: false`; local reasoning ran and produced an answer. |
| Cloud uses the real configured provider after explicit approval | Preview exited `3` and printed the exact payload (11,128 bytes). Approved run sent that exact payload (hash verified, 11,220 bytes after token-bound change) to `https://ollama.com/api/chat`; result `backend: cloud`, model `deepseek-v4.1-flash:1214`. |
| Both modes use the same local retrieval pipeline | Local and cloud runs used the same `prepare_reason`/`retrieve` path; Q1 retrieved 18 (local) vs 17 (cloud at budget 3500; first cloud run included one additional passage when the plan differed) and Q2 15 vs 16, with the same canonical evidence cards. |
| Citation validation remains active | Cloud Q1: 14 findings, 0 flagged, 17 valid / 0 invalid citations. Cloud Q2: 12 findings, 0 flagged, 15 valid / 0 invalid. Local Q1: 5 findings, 1 flagged, 5 valid / 0 invalid; local Q2: 1 finding, 0 flagged, 1 valid / 0 invalid. |
| Cancelling approval prevents transmission | UI tests: no approval and wrong hash leave the stand-in call log empty; CLI preview exits without a request. |
| Provider errors do not modify stored knowledge | Forced HTTP 503 test raised `LLM_UNAVAILABLE`, consumed the call bound and left the graph file byte-identical. |
| No production data changed | Production graph SHA-256 unchanged; all acceptance work was on temporary copies outside the repository. |

### Answer usefulness (not only citation counts)

- **Q1 — RTX 3050 4B strategy.** Cloud (`deepseek-v4.1-flash:1214`) gave a coherent three-lever
  strategy (4-bit GPTQ-style weights, PagedAttention/vLLM KV blocks, KIVI low-bit KV cache),
  used the computed 1.863 GiB 4-bit weight estimate explicitly as a calculation, stated that
  RTX 3050 compatibility is unmeasured, separated a derived combination from an experimentally
  verified result, and listed the missing empirical measurements. Local 4B produced a broader
  but shallower answer with one flagged finding and did not combine the three mechanisms as
  clearly. Cloud synthesis latency was 5.81 s with 2,704 prompt + 1,672 completion = 4,376
  tokens (provider count); local synthesis took 417.88 s with 3,879 tokens for the same
  question class (the local call's total model latency; wall time 493.61 s).
- **Q2 — Compare KTO and DPO.** Cloud produced 12 findings and 6,709 answer characters, clearly
  distinguishing DPO's loss and experimental claims from the corpus' single KTO-vs-DPO statement
  and naming the missing empirical comparison. Local produced one DIRECT finding, one valid
  citation and 5,275 answer characters, correctly reporting insufficient comparison evidence
  but providing much less synthesis. This is a usefulness observation on two questions, not a
  benchmark; deterministic verification still cannot prove entailment.

## 3. Tests and commands

- `python3 -m py_compile kg.py ui.py tests/test_kg_v14_cloud.py` → OK.
- New `tests/test_kg_v14_cloud.py` (9 tests): cloud blocked without exact approval, wrong hash,
  exact approval and cache replay; local never calls cloud; missing key; call/token limits and
  provider error leave the graph unchanged; credential header and usage metadata; UI shows the
  exact payload, refuses stale/wrong hashes, sends once after approval for Reason and Solve;
  CLI approver exact-hash/interactive behavior and CLI cloud preview exiting 3 without sending;
  prepared payload reused without a second plan.
- `KG_DATA_DIR=<kg-data> python3 -m pytest tests/test_kg_*.py -q` → **146 passed** after the
  final code edits (including 9 KG-14 tests).
- Secret scan of changed files found only the `Authorization: Bearer` construction in `kg.py`;
  no literal key in source, tests, example config or docs.

## 4. Boundaries and limitations

- GLiNER2, embeddings, retrieval, claim extraction and graph schema/storage were not changed.
- Cloud is opt-in and available only in Reasoning and Solve; standard `ask` remains local.
- Local mode never falls back to cloud. A cloud request never silently sends a different
  payload: any changed payload shows a new disclosure and requires approval.
- The cloud path sends the same retrieved passages that local synthesis uses; the user explicitly
  approves that disclosure in the UI. The API key must be supplied by the operator
  (`KG_CLOUD_LLM_API_KEY` env or git-ignored `kg.local.env`); the repository contains no key.
- The cloud response quality depends on the provider model and is not verified as scientific
  truth; all existing deterministic checks and labels remain active.
