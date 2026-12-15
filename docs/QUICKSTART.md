# Quick Start

From a clean checkout to a paper in the graph. Commands run from the repository root unless
stated; the startup scripts work from any directory.

## 1. Base requirements

- Python 3.11+ (`python3 --version`)
- `pdftotext`, `pdfinfo` (poppler) and, for scanned PDFs, `pdftoppm` + `tesseract`
- `curl` (used by the startup scripts' readiness checks)
- An Ollama server with a chat model, on this host or another one

```bash
# macOS
brew install poppler tesseract
# Debian/Ubuntu
sudo apt install poppler-utils tesseract-ocr curl
```

## 2. Extractors

Two isolated environments, both outside `kg.py`'s dependency graph. The engine itself needs no
third-party package; these run as separate processes.

```bash
# GLiNER2 entity extractor (torch is the heavy part)
python3 -m venv .venv-gliner
.venv-gliner/bin/pip install torch transformers 'gliner2[local]'
.venv-gliner/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("fastino/gliner2.5-base-v1",
                  revision="54785d51df8d86a0d8f2eb212fec15871aad2c4d")
EOF

# BGE-small embedder (optional: without it, retrieval is lexical + graph only)
python3 -m venv .venv-embed
.venv-embed/bin/pip install torch transformers
.venv-embed/bin/python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('BAAI/bge-small-en-v1.5')"
```

On Intel macOS, `torch==2.2.2` is the last release with an `x86_64` wheel. `gliner2` and
`transformers` are pinned by `gliner_server.py`'s contract; a newer transformer that changes
the extraction output would break span equality.

Note the snapshot path printed by `snapshot_download` — `GLINER_MODEL_DIR` needs the
`snapshots/<revision>` directory itself, not the cache root.

## 3. Configuration

```bash
cp kg.local.env.example kg.local.env     # git-ignored
```

Edit at least:

```ini
GLINER_MODEL_DIR=/absolute/path/to/hf-cache/hub/models--fastino--gliner2.5-base-v1/snapshots/54785d51df8d86a0d8f2eb212fec15871aad2c4d
KG_EMBED_PYTHON=/absolute/path/to/repo/.venv-embed/bin/python
KG_LLM_URL=http://127.0.0.1:11434/api/chat
KG_LLM_MODEL=qwen3:4b-instruct
```

If the model runs on another host, set `KG_LLM_URL` to that host's address; the UI, worker and
reasoning then all use it. `KG_GLINER_URL` stays local unless you serve the extractor elsewhere.

## 4. Run

Three terminals. Each script resolves the repository root, so the current directory does not
matter.

```bash
scripts/start-gliner.sh     # local extractor; "already running" if it answers
scripts/start-worker.sh     # drains the claim queue; Ctrl-C finishes the chunk in flight
scripts/start-ui.sh         # http://127.0.0.1:8765
```

Each script refuses with a specific message when a prerequisite is missing (no interpreter, no
`GLINER_MODEL_DIR`, no graph file) rather than failing halfway.

## 5. Add a paper

Through the interface: open `http://127.0.0.1:8765`, confirm the service panel shows GLiNER2,
Ollama and SQLite available, choose the PDF, **Ingest PDF**.

Or from the CLI:

```bash
python3 kg.py ingest-pdf paper.pdf
python3 kg.py stats
python3 kg.py claims-queue          # schedule claim extraction for the new paper
scripts/start-worker.sh             # already running? it picks the paper up itself
```

The paper is searchable immediately. Claims appear chunk by chunk as the worker processes it;
watch with `python3 kg.py claim-runs`.

## 6. Ask and inspect

```bash
python3 kg.py ask "How does KTO differ from DPO?"
python3 kg.py retrieve "What connects The Pile and GPT-3?"    # evidence only, no model
python3 kg.py claims FlashAttention --limit 10
python3 kg.py reason "Estimate 4-bit weight storage of a 4B-parameter model"
```

## 7. Verify the installation

```bash
curl -s http://127.0.0.1:8001/health          # GLiNER2: model, snapshot, threads, load time
curl -s http://127.0.0.1:11434/api/tags       # Ollama: the configured model must be listed
python3 kg.py stats                           # graph reachable and populated
python3 kg.py index-status                    # embedding coverage
python3 -m pytest tests/test_kg_*.py -q       # product test suite, per file if slow
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `GLINER_SERVER_UNREACHABLE` | Extractor not started. `scripts/start-gliner.sh`; check `/health` |
| `REFUSED: GLINER_MODEL_DIR is unset` | Set it to the `snapshots/<revision>` directory |
| `REFUSED: no GLiNER2 interpreter` | `KG_GLINER_PYTHON` wrong or venv missing |
| `LLM_UNAVAILABLE` | Ollama unreachable, or `KG_LLM_URL` points at the wrong host/port |
| `LLM_FAILED` on a slow machine | Raise `KG_LLM_TIMEOUT` (seconds) in `kg.local.env` |
| `EMBED_RUNTIME_MISSING` | `KG_EMBED_PYTHON` does not have `torch`+`transformers` |
| `REFUSED:GRAPH_NOT_FOUND` | No graph file; restore a backup before starting |
| `REFUSED:SCHEMA_OUTDATED` | Back up, then `python3 kg.py migrate` |
| UI reaches nothing, no error | Another interface already owns the port; the script says so |
| Claims never progress | Worker not running, or the paper is `PAUSED`/`FAILED`: `claim-runs`, then `claims-resume` |

`python3 kg.py backup <file>` before any migration. The interface and worker may stay up during
a backup; stop them for a restore.
