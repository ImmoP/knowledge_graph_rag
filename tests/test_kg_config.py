"""Portable configuration: the local file is read, the environment wins over it, and a CLI
flag wins over both. No personal host, path or model is baked into the product."""
import os
import subprocess
import sys

import pytest

import kg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_the_local_file_sets_only_unset_values(tmp_path):
    path = tmp_path / "kg.local.env"
    path.write_text("# a comment\nKG_LLM_MODEL=from-file\nKG_LLM_URL='http://host:11434/api/chat'\n"
                    "not an assignment\n", encoding="utf-8")
    environ = {"KG_LLM_MODEL": "from-environment"}
    loaded = kg.load_local_config(path, environ)
    assert environ["KG_LLM_MODEL"] == "from-environment", "the environment wins over the file"
    assert environ["KG_LLM_URL"] == "http://host:11434/api/chat", "quotes are stripped"
    assert loaded == {"KG_LLM_URL": "http://host:11434/api/chat"}


def test_a_missing_config_file_is_not_an_error(tmp_path):
    assert kg.load_local_config(tmp_path / "absent.env", {}) == {}


def _import_kg(env):
    """The values `kg.py` binds at import time, in a fresh process."""
    out = subprocess.run(
        [sys.executable, "-c", "import kg; print(kg.LLM_URL, kg.LLM_MODEL, kg.GLINER_ENDPOINT)"],
        cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    return out.stdout.split()


def test_the_process_environment_wins_over_the_local_file(tmp_path):
    config = tmp_path / "kg.local.env"
    config.write_text("KG_LLM_URL=http://file-host:11434/api/chat\nKG_LLM_MODEL=file-model\n",
                      encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KG_", "GLINER_"))}
    env["KG_CONFIG_FILE"] = str(config)
    assert _import_kg(env) == ["http://file-host:11434/api/chat", "file-model",
                              "http://127.0.0.1:8001/extract"]

    env["KG_LLM_MODEL"] = "runtime-model"
    env["KG_GLINER_URL"] = "http://gliner-host:8001/extract"
    assert _import_kg(env) == ["http://file-host:11434/api/chat", "runtime-model",
                              "http://gliner-host:8001/extract"]


def test_no_default_names_a_private_host():
    """The product defaults are loopback; an operator points it at another host by setting it."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KG_", "GLINER_"))}
    env["KG_CONFIG_FILE"] = os.path.join(ROOT, "absent-for-this-test.env")
    assert _import_kg(env) == ["http://127.0.0.1:11434/api/chat", "qwen3:4b-instruct",
                              "http://127.0.0.1:8001/extract"]


def test_the_corpus_gate_matches_what_is_actually_on_disk(tmp_path, monkeypatch):
    """The unpublished corpus is skipped when absent and exercised when present."""
    text = tmp_path / "text.txt"
    rows = tmp_path / "rows.jsonl"
    monkeypatch.setattr(kg, "DOCS", {"R030": {"text": str(text), "candidates": str(rows)}})
    assert not kg.corpus_available(), "an absent text must close the gate"
    text.write_text("text", encoding="utf-8")
    assert not kg.corpus_available(), "an absent extraction baseline must close it too"
    rows.write_text("{}\n", encoding="utf-8")
    assert kg.corpus_available(), "every artifact present must open the gate"


def test_the_worker_records_its_own_model_and_never_reuses_another_models_cursor(tmp_path,
                                                                                monkeypatch):
    """The provenance guarantee: a claim's extraction_model is the model that answered it, and
    a model switch cannot silently finish a paper from the previous model's chunks."""
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    text = "BGE is a retrieval model. " * 40
    (tmp_path / "P.txt").write_text(text, encoding="utf-8")
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.integrate(db, "P", "Paper", text, str(tmp_path / "P.txt"),
                 kg.hashlib.sha256(text.encode()).hexdigest(), "TEST",
                 [("method", "BGE", 0, 3, 0.9)], [], "2026-12-12T00:00:00+00:00")
    monkeypatch.setattr(kg, "chunks", lambda t: [(0, 76), (76, len(t))])
    monkeypatch.setattr(kg, "llm_chat", lambda *a, **k: '{"claims": []}')
    kg.enqueue_papers(db, ["P"], model="model-a")
    while kg.worker_step(db, model="model-a"):
        pass

    kg.enqueue_papers(db, ["P"], model="model-b")
    assert db.execute("SELECT model, done, claims FROM claim_runs WHERE paper_id='P'"
                      ).fetchone() == ("model-b", "", 0)
