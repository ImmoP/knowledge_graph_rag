#!/usr/bin/env python3
"""KG-08 embedding subprocess: one JSON request per stdin line, one JSON reply per stdout line.

    printf '%s\n' '{"model":"BAAI/bge-small-en-v1.5","texts":["..."]}' | python3 embed.py

Line-delimited on purpose: kg.py keeps one child alive for a whole indexing pass, so the model
is loaded once and each batch is committed by the parent as it arrives. kg.py stays
standard-library only, an embedding failure cannot take the graph down, and the operator points
KG_EMBED_PYTHON at whatever interpreter has torch+transformers.

CPU only, no network: the model is resolved from the local Hugging Face cache and a revision may
be pinned in the model identity ("name@revision"). An uncached revision is an error, never a
download.
"""
import json
import os
import sys
from pathlib import Path

MAX_TOKENS = 512        # bge-small's position limit; longer text would be silently truncated


def snapshot(name, revision=None):
    """The cached model directory. `KG_EMBED_MODEL_DIR` overrides the cache."""
    model_dir = os.environ.get("KG_EMBED_MODEL_DIR")
    if model_dir:
        return Path(model_dir)
    hub = Path(os.environ.get("HF_HOME") or "~/.cache/huggingface").expanduser() / "hub"
    snapshots = hub / ("models--" + name.replace("/", "--")) / "snapshots"
    found = sorted(p for p in snapshots.glob("*") if (p / "config.json").exists()) \
        if snapshots.is_dir() else []
    if revision:
        found = [p for p in found if p.name.startswith(revision)]
    if not found:
        raise LookupError(f"EMBED_MODEL_NOT_CACHED:{snapshots}")
    return found[-1]


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    try:
        import torch
        from torch.nn.functional import normalize
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        print(json.dumps({"error": f"EMBED_RUNTIME_MISSING:{exc}: torch and transformers must be "
                                   f"installed in the interpreter named by KG_EMBED_PYTHON"}),
              flush=True)
        return 3
    torch.set_num_threads(int(os.environ.get("KG_EMBED_THREADS") or 2))
    loaded = {}
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            name, _, revision = request["model"].partition("@")
            key = (name, revision)
            if key not in loaded:
                path = snapshot(name, revision or None)
                loaded[key] = (AutoTokenizer.from_pretrained(str(path), local_files_only=True),
                               AutoModel.from_pretrained(str(path), local_files_only=True).eval(),
                               f"{name}@{path.name[:8]}")
            tokenizer, model, identity = loaded[key]
            texts = [str(t) for t in request.get("texts") or []]
            vectors = []
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    batch = tokenizer(texts[i:i + 16], padding=True, truncation=True,
                                      max_length=MAX_TOKENS, return_tensors="pt")
                    hidden = model(**batch).last_hidden_state[:, 0]     # bge: CLS pooling
                    vectors.extend(normalize(hidden, p=2, dim=1).tolist())
            reply = {"model": identity, "dim": len(vectors[0]) if vectors else 0,
                     "vectors": vectors}
        except Exception as exc:      # one bad request must not end a whole indexing pass
            reply = {"error": f"{type(exc).__name__}:{exc}"}
        print(json.dumps(reply), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
