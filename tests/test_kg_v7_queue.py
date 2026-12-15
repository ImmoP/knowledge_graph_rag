"""KG-07 checks: persistent extraction queue, pause/resume, crash recovery, bounded retry.

The model is the same JSON-speaking stand-in the KG-06 tests use; the graphs are temp files.
"""
import json

import pytest

import kg

TEXT = (
    "FlashAttention-2 reaches training speed of up to 225 TFLOPs/s per A100 GPU. "
    "We compare against a standard attention implementation. "
    "FlashAttention is already 2-4x faster than a standard attention implementation."
)
CLAIM = {"subject": "FlashAttention-2", "predicate": "reaches 225 TFLOPs/s", "value": "225",
         "unit": "TFLOPs/s", "role": "RESULT",
         "evidence": "FlashAttention-2 reaches training speed of up to 225 TFLOPs/s per "
                     "A100 GPU."}


def build(tmp_path, monkeypatch, name="kg.sqlite3", chunks=None):
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    (tmp_path / "P.txt").write_text(TEXT, encoding="utf-8")
    db = kg.connect(tmp_path / name)
    kg.integrate(db, "P", "Paper", TEXT, str(tmp_path / "P.txt"),
                 kg.hashlib.sha256(TEXT.encode()).hexdigest(), "TEST",
                 [("method", "FlashAttention-2", 0, 16, 0.9)], [],
                 "2026-12-12T00:00:00+00:00")
    if chunks:
        monkeypatch.setattr(kg, "chunks", lambda text: chunks)
    return db


def fake_model(calls, fail_at=None):
    def chat(messages, **kw):
        calls.append(1)
        if fail_at and len(calls) >= fail_at:
            raise kg.ExtractionError("LLM_UNAVAILABLE:test")
        return json.dumps({"claims": [CLAIM]})
    return chat


def status(db, paper="P"):
    return db.execute("SELECT status FROM claim_runs WHERE paper_id=?", (paper,)).fetchone()[0]


def test_only_scheduled_papers_are_worked_and_complete_is_never_requeued(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    assert kg.next_job(db) is None, "an unscheduled paper is not picked up by the worker"
    assert kg.enqueue_papers(db, ["P"])["queued"] == ["P"]
    assert status(db) == "PENDING"
    assert kg.enqueue_papers(db, ["P"])["queued"] == ["P"], "enqueueing twice is one queue row"
    assert db.execute("SELECT count(*) FROM claim_runs").fetchone()[0] == 1

    monkeypatch.setattr(kg, "llm_chat", fake_model([]))
    assert kg.worker_step(db)["status"] == "COMPLETE"
    assert kg.next_job(db) is None
    assert kg.enqueue_papers(db, ["P"]) == {"queued": [], "skipped_complete": ["P"]}
    assert status(db) == "COMPLETE"


def test_pause_stops_between_chunks_and_resume_continues_without_re_asking(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch, chunks=[(0, 76), (76, 150), (150, len(TEXT))])
    kg.enqueue_papers(db, ["P"])
    calls = []
    monkeypatch.setattr(kg, "llm_chat", fake_model(calls))

    assert kg.worker_step(db)["status"] == "PROGRESS"
    done_after_one = db.execute("SELECT done FROM claim_runs WHERE paper_id='P'").fetchone()[0]
    assert done_after_one == "0" and status(db) == "PENDING"

    kg.set_queue_state(db, "P", "PAUSED", "operator")
    assert kg.worker_step(db) is None, "a paused paper is not selected"

    kg.set_queue_state(db, "P", "PENDING", "resumed")
    kg.worker_step(db)
    kg.worker_step(db)
    assert status(db) == "COMPLETE"
    assert len(calls) == 3, "each chunk is asked exactly once across pause and resume"
    run = db.execute("SELECT done, claims FROM claim_runs WHERE paper_id='P'").fetchone()
    assert run[0] == "0,1,2" and run[1] >= 1


def test_a_run_left_running_by_a_dead_process_resumes_without_losing_chunks(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch, chunks=[(0, 76), (76, 150), (150, len(TEXT))])
    kg.enqueue_papers(db, ["P"])
    calls = []
    monkeypatch.setattr(kg, "llm_chat", fake_model(calls))
    kg.worker_step(db)

    # Simulate a kill: the row is left RUNNING by a pid that no longer exists.
    with db:
        db.execute("UPDATE claim_runs SET status='RUNNING', worker='999999' WHERE paper_id='P'")
    db.close()
    db = kg.connect(tmp_path / "kg.sqlite3")      # a fresh process
    assert kg.recover_stale_runs(db) == 1
    assert status(db) == "PENDING"
    with db:      # a restart while the owning worker is alive must not reset its claim
        db.execute("UPDATE claim_runs SET status='RUNNING', worker=? WHERE paper_id='P'",
                   (str(kg.os.getpid()),))
    assert kg.recover_stale_runs(db) == 0
    assert status(db) == "RUNNING"
    with db:
        db.execute("UPDATE claim_runs SET status='PENDING', worker=NULL WHERE paper_id='P'")

    monkeypatch.setattr(kg, "llm_chat", fake_model(calls))
    while kg.worker_step(db):
        pass
    assert status(db) == "COMPLETE"
    assert len(calls) == 3, f"3 chunks, chunk 0 kept across the crash, got {len(calls)} calls"


def test_failure_is_bounded_and_leaves_the_paper_and_its_knowledge_intact(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    kg.enqueue_papers(db, ["P"])
    monkeypatch.setattr(kg, "llm_chat", fake_model([], fail_at=1))

    for attempt in range(1, kg.MAX_ATTEMPTS + 1):
        result = kg.worker_step(db)
        assert result["status"] == ("FAILED" if attempt == kg.MAX_ATTEMPTS else "RETRY")
        row = db.execute("SELECT status, attempts, detail FROM claim_runs"
                         " WHERE paper_id='P'").fetchone()
        assert row[1] == attempt and "LLM_UNAVAILABLE" in row[2]
        if attempt < kg.MAX_ATTEMPTS:
            assert row[0] == "PENDING"
            with db:   # the backoff would otherwise keep it out of the queue for minutes
                db.execute("UPDATE claim_runs SET next_attempt_at=NULL WHERE paper_id='P'")
    assert status(db) == "FAILED"
    assert kg.worker_step(db) is None, "an exhausted paper is not retried for ever"
    assert db.execute("SELECT count(*) FROM papers WHERE paper_id='P'").fetchone()[0] == 1
    assert db.execute("SELECT count(*) FROM mentions WHERE paper_id='P'").fetchone()[0] == 1
    assert db.execute("SELECT count(*) FROM search WHERE paper_id='P'").fetchone()[0] > 0, \
        "the paper stays searchable and its graph rows are untouched"


def test_a_failed_paper_is_retried_by_the_operator_and_keeps_its_finished_chunks(tmp_path,
                                                                              monkeypatch):
    db = build(tmp_path, monkeypatch, chunks=[(0, 76), (76, len(TEXT))])
    kg.enqueue_papers(db, ["P"])
    calls = []
    monkeypatch.setattr(kg, "llm_chat", fake_model(calls, fail_at=2))
    kg.worker_step(db)                                   # chunk 0 stored
    with db:
        db.execute("UPDATE claim_runs SET next_attempt_at=NULL WHERE paper_id='P'")
    kg.worker_step(db)                                   # chunk 1 fails
    kg.set_queue_state(db, "P", "PENDING", "retry requested")
    monkeypatch.setattr(kg, "llm_chat", fake_model(calls))
    assert kg.worker_step(db)["status"] == "COMPLETE"
    assert len(calls) == 3, "chunk 0 was not asked again after the failure"
    assert db.execute("SELECT count(*) FROM claims").fetchone()[0] == 1


def test_ingestion_queues_extraction_instead_of_running_it(tmp_path, monkeypatch):
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(kg, "canonical_text", lambda pdf: (TEXT, "PDFTOTEXT_LAYOUT", 1))
    monkeypatch.setattr(kg, "check_gliner", lambda: None)
    monkeypatch.setattr(kg, "gliner_extract", lambda chunk: {"entities": {
        label: ([{"text": "FlashAttention-2", "confidence": 0.9, "start": 0, "end": 16}]
                if label == "method" else [])
        for label in kg.GLINER_LABELS}})
    monkeypatch.setattr(kg, "llm_chat", lambda *a, **k: pytest.fail("ingestion called the LLM"))
    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(b"%PDF-1.7 fake")
    db = kg.connect(tmp_path / "kg.sqlite3")
    result = kg.ingest_pdf(db, pdf, "2026-12-12T00:00:00+00:00")
    assert result["status"] == "INGESTED" and result["claims"] == "QUEUED"
    assert status(db, result["paper"]) == "PENDING"
    assert db.execute("SELECT count(*) FROM claims").fetchone()[0] == 0
    # Searchable immediately: the full-text index was written in the ingestion transaction.
    hits, _ = kg.fts_match(db, ["flashattention"], 5)
    assert hits


def test_a_chunk_with_no_accepted_claim_advances_the_cursor_once_per_model(tmp_path,
                                                                         monkeypatch):
    """The worker stamps its own model on the row: a step that accepts nothing still finishes
    its chunk, and a later step must not re-ask it or count its rejections again."""
    db = build(tmp_path, monkeypatch, chunks=[(0, 76), (76, len(TEXT))])
    kg.enqueue_papers(db, ["P"], model="scheduled-model")
    calls = []

    def rejecting(messages, **kw):        # a model that answers, with nothing that validates
        calls.append(1)
        return json.dumps({"claims": [{"subject": "X", "predicate": "y", "role": "RESULT",
                                       "evidence": "not a sentence of this paper"}]})

    monkeypatch.setattr(kg, "llm_chat", rejecting)
    assert kg.worker_step(db, model="runtime-model")["status"] == "PROGRESS"
    run = db.execute("SELECT model, done, claims, rejected FROM claim_runs"
                     " WHERE paper_id='P'").fetchone()
    assert run == ("runtime-model", "0", 0, 1), "the chunk is finished and the model is its own"

    assert kg.worker_step(db, model="runtime-model")["status"] == "COMPLETE"
    assert len(calls) == 2, "chunk 0 was not asked a second time"
    assert db.execute("SELECT done, rejected FROM claim_runs WHERE paper_id='P'"
                      ).fetchone() == ("0,1", 2)


def test_a_model_switch_reprocesses_a_completed_paper_and_a_stopped_one_keeps_its_cursor(
        tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch, chunks=[(0, 76), (76, len(TEXT))])
    kg.enqueue_papers(db, ["P"], model="model-a")
    monkeypatch.setattr(kg, "llm_chat", fake_model([]))
    while kg.worker_step(db, model="model-a"):
        pass
    assert db.execute("SELECT done FROM claim_runs WHERE paper_id='P'").fetchone()[0] == "0,1"

    # A different model must re-ask every chunk: the stored answers belong to model A.
    assert kg.enqueue_papers(db, ["P"], model="model-b")["queued"] == ["P"]
    assert db.execute("SELECT model, done, claims, rejected FROM claim_runs WHERE paper_id='P'"
                      ).fetchone() == ("model-b", "", 0, 0)

    # A stopped run keeps its finished chunks: another model does not invalidate them.
    kg.worker_step(db, model="model-b")
    kg.enqueue_papers(db, ["P"], model="model-b")
    assert db.execute("SELECT done FROM claim_runs WHERE paper_id='P'").fetchone()[0] == "0"


def test_queue_summary_counts_finished_chunks_and_claims(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch, chunks=[(0, 76), (76, len(TEXT))])
    kg.enqueue_papers(db, ["P"])
    monkeypatch.setattr(kg, "llm_chat", fake_model([]))
    kg.worker_step(db)
    summary = kg.queue_summary(db)
    assert summary["states"]["PENDING"] == 1 and summary["chunks_done"] == 1
    assert summary["chunks_total"] == 2 and summary["claims"] >= 1
