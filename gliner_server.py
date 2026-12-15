"""Local CPU GLiNER2 endpoint: the frozen /extract contract on 127.0.0.1:8001.

Same request ({"text"}), same response ({"entities": {label: [{text, confidence, start, end}]}}),
same labels, same internal threshold 0.5 and same post-filter floor 0.75 as the frozen
remote server it replaces (FOUNDATIONAL_AI_V5_DEV_GLINER_RUNTIME_FREEZE_V2.json). Torch is imported
only when the model loads, so this module imports on the standard library alone and kg.py
keeps running where no torch exists.

Run with the dedicated interpreter that has gliner2+torch, from the repository root:

    .venv-gliner/bin/python gliner_server.py

`GLINER_MODEL_DIR` (or `scripts/start-gliner.sh`, which reads it from `kg.local.env`) points at
the pinned snapshot directory; without it the standard Hugging Face cache is searched.
"""

import json
import math
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_REPOSITORY = "fastino/gliner2.5-base-v1"
MODEL_SNAPSHOT = "54785d51df8d86a0d8f2eb212fec15871aad2c4d"
INTERNAL_THRESHOLD = 0.5
FLOOR = 0.75
HOST, PORT = "127.0.0.1", 8001
THREADS = 2

# Frozen entity descriptions, verbatim from FOUNDATIONAL_AI_V5_DEV_GLINER_RUNTIME_FREEZE_V2.json.
LABELS = {
    "method": "A specifically named machine learning method, model, architecture, retrieval "
              "system, QA system, or algorithm with its own identity. Exclude generic "
              "components, roles, technical descriptions, LaTeX commands, packages, macros, "
              "formatting tokens, and person names.",
    "dataset": "A specifically named dataset, benchmark, evaluation corpus, or QA dataset with "
               "its own identity. Exclude generic descriptions of data, questions, corpora, "
               "collections, LaTeX packages, macros, and names that are not locally supported "
               "as datasets or benchmarks.",
    "task": "An explicitly identified machine learning or NLP task category. Exclude vague "
            "activities, processing steps, components, methods, datasets, LaTeX commands, "
            "macros, and formatting tokens.",
    "metric": "A specifically named evaluation metric or established quantitative measure with "
              "its own identity. Exclude generic quantities, resource constraints, vague "
              "performance descriptions, and formatting tokens.",
}

_model = None
_lock = threading.Lock()        # one generation at a time, as the frozen single-worker server
_load_seconds = None


def filter_entities(text, entities, floor=FLOOR):
    """Keep only in-bounds, non-finite-free entities at or above the post-filter floor."""
    out = {}
    for label in LABELS:
        kept = []
        for entity in entities.get(label) or []:
            start, end, surface = entity.get("start"), entity.get("end"), entity.get("text")
            confidence = entity.get("confidence")
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                continue
            if not isinstance(surface, str) or text[start:end] != surface:
                continue
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                continue
            confidence = float(confidence)
            if not math.isfinite(confidence) or confidence < floor:
                continue
            kept.append({"text": surface, "confidence": confidence, "start": start, "end": end})
        out[label] = kept
    return out


def load_model():
    global _model, _load_seconds
    if _model is not None:
        return _model
    snapshot = os.environ.get("GLINER_MODEL_DIR") or os.path.join(
        os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub",
        "models--" + MODEL_REPOSITORY.replace("/", "--"), "snapshots", MODEL_SNAPSHOT)
    if not os.path.isdir(snapshot):
        raise SystemExit(f"REFUSED:GLINER_MODEL_DIR_NOT_FOUND:{snapshot}\n"
                         "Set GLINER_MODEL_DIR to the pinned snapshot directory.")
    os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch                                    # noqa: PLC0415 - stdlib-only import path
    from gliner2 import AutoExtractor               # noqa: PLC0415
    torch.set_num_threads(THREADS)
    started = time.monotonic()
    _model = AutoExtractor.from_pretrained(snapshot, map_location="cpu")
    _load_seconds = time.monotonic() - started
    return _model


def extract(text):
    """One POST body: {"text"} -> {"entities": {four labels: [{text, confidence, start, end}]}}."""
    model = load_model()
    with _lock:
        result = model.extract_entities(text, LABELS, threshold=INTERNAL_THRESHOLD,
                                        include_spans=True, include_confidence=True)
    return {"entities": filter_entities(text, result.get("entities") or {})}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):     # one line per request; kg.py output stays readable
        print(f"{self.address_string()} {fmt % args}", flush=True)

    def send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self.send_json(200, {
                "status": "ok" if _model is not None else "loading",
                "model": MODEL_REPOSITORY, "snapshot": MODEL_SNAPSHOT,
                "device": "cpu", "threads": THREADS,
                "labels": list(LABELS), "floor": FLOOR,
                "load_seconds": _load_seconds})
        self.send_json(404, {"error": "NOT_FOUND"})

    def do_POST(self):
        if self.path != "/extract":
            return self.send_json(404, {"error": "NOT_FOUND"})
        length = int(self.headers.get("Content-Length") or 0)
        try:
            request = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self.send_json(400, {"error": "INVALID_JSON"})
        text = request.get("text") if isinstance(request, dict) else None
        if not isinstance(text, str):
            return self.send_json(400, {"error": "TEXT_REQUIRED"})
        try:
            return self.send_json(200, extract(text))
        except Exception as exc:           # a model failure is a 500, never a silent empty body
            return self.send_json(500, {"error": f"EXTRACTION_FAILED:{exc}"})


def main():
    load_model()                       # load before binding: /health never lies about readiness
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"GLiNER2 {MODEL_REPOSITORY}@{MODEL_SNAPSHOT[:8]} cpu threads={THREADS} "
          f"on http://{HOST}:{PORT}/extract (loaded in {_load_seconds:.1f}s)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
